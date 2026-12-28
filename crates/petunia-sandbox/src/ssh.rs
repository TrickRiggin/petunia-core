// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    validate_profile_name, validate_relative_path, ArtifactMeta, BoxAsyncRead, BoxAsyncWrite,
    ExecRequest, ExecResult, PrunePolicy, PruneReport, ProvisionedWorkspace, SandboxBackend,
    SandboxError, SandboxHealth, MAX_ARTIFACT_BYTES, STREAM_CHUNK_BYTES,
};
use async_trait::async_trait;
use base64::Engine as _;
use russh::client::{self, Handle, RekeyServerKey};
use russh::keys::{Algorithm, PrivateKey, PrivateKeyWithHashAlg, PublicKey, PublicKeyOrCertificate};
use russh::ChannelMsg;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

const IDLE_SESSION_TTL: Duration = Duration::from_secs(240);
const MAX_CONTROL_LINE_BYTES: usize = 256 * 1024 * 1024 + 4 * 1024 * 1024;
const MAX_CHUNK_CONTROL_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Generated Ed25519 SSH keypair (OpenSSH PEM private key + `ssh-ed25519 ...` public key).
#[derive(Clone)]
pub struct Ed25519Keypair {
    pub public_key_openssh: String,
    pub private_key_openssh: String,
}

impl fmt::Debug for Ed25519Keypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ed25519Keypair")
            .field("public_key_openssh", &self.public_key_openssh)
            .field("private_key_openssh", &"[REDACTED]")
            .finish()
    }
}

impl Ed25519Keypair {
    /// Generates a fresh Ed25519 SSH keypair using `ring::rand::SystemRandom`.
    pub fn generate() -> Result<Self, SandboxError> {
        use ring::rand::{SecureRandom, SystemRandom};
        use russh::keys::ssh_key::private::{Ed25519Keypair as SshEd25519Keypair, KeypairData};
        use russh::keys::ssh_key::LineEnding;

        let rng = SystemRandom::new();
        let mut seed = [0u8; 32];
        rng.fill(&mut seed)
            .map_err(|_| SandboxError::Unavailable("CSPRNG failure generating Ed25519 seed".into()))?;
        let ed = SshEd25519Keypair::from_seed(&seed);
        let priv_key = PrivateKey::new(KeypairData::Ed25519(ed), "")
            .map_err(|e| SandboxError::InvalidInput(format!("failed to construct Ed25519 key: {e}")))?;
        let pem = priv_key
            .to_openssh(LineEnding::LF)
            .map_err(|e| SandboxError::InvalidInput(format!("failed to encode OpenSSH PEM: {e}")))?
            .to_string();
        let pub_openssh = priv_key
            .public_key()
            .to_openssh()
            .map_err(|e| SandboxError::InvalidInput(format!("failed to encode public key: {e}")))?;
        Ok(Self {
            public_key_openssh: pub_openssh,
            private_key_openssh: pem,
        })
    }

    pub fn from_openssh_private(private_pem: &str) -> Result<Self, SandboxError> {
        let priv_key = PrivateKey::from_openssh(private_pem)
            .map_err(|e| SandboxError::InvalidInput(format!("invalid OpenSSH private key: {e}")))?;
        if priv_key.algorithm() != Algorithm::Ed25519 {
            return Err(SandboxError::InvalidInput(
                "only Ed25519 SSH keys are permitted".into(),
            ));
        }
        let pub_openssh = priv_key
            .public_key()
            .to_openssh()
            .map_err(|e| SandboxError::InvalidInput(format!("failed to encode public key: {e}")))?;
        Ok(Self {
            public_key_openssh: pub_openssh,
            private_key_openssh: private_pem.to_string(),
        })
    }
}

/// Resolves per-profile Ed25519 private keys (in OpenSSH PEM format) for employee SSH exec connections.
pub use russh::keys::PrivateKey as SshPrivateKey;

/// Parses and validates an OpenSSH PEM Ed25519 private key.
pub fn parse_ed25519_private_key(pem: &str) -> Result<Arc<SshPrivateKey>, SandboxError> {
    let key = PrivateKey::from_openssh(pem)
        .map_err(|e| SandboxError::InvalidInput(format!("invalid Ed25519 private key: {e}")))?;
    if key.algorithm() != Algorithm::Ed25519 {
        return Err(SandboxError::InvalidInput(
            "profile SSH key must be Ed25519".into(),
        ));
    }
    Ok(Arc::new(key))
}

/// Prepared profile Ed25519 key material for sandbox provisioning *before* committing user
/// enrollment or authority mutations in Postgres.
pub struct PreparedEnrollmentKey {
    pub public_key_openssh: String,
    /// When `Some`, newly generated `(aes_gcm_encrypted_private_key, public_key_openssh)` ready
    /// to persist atomically only after `SandboxBackend::provision` succeeds.
    pub pending_encrypted_key: Option<(Vec<u8>, String)>,
}

#[async_trait]
pub trait ProfileKeyProvider: Send + Sync {
    async fn private_key_for_profile(&self, profile: &str) -> Result<Arc<PrivateKey>, SandboxError>;

    /// Prepares a profile's public key for `SandboxBackend::provision` WITHOUT mutating database
    /// state so a failed provision never leaves an unprovisioned user or authority escalation.
    async fn prepare_enrollment_key(
        &self,
        profile: &str,
    ) -> Result<PreparedEnrollmentKey, SandboxError> {
        let key = self.private_key_for_profile(profile).await?;
        let public_key_openssh = key
            .public_key()
            .to_openssh()
            .map_err(|e| SandboxError::InvalidInput(format!("failed to encode public key: {e}")))?;
        Ok(PreparedEnrollmentKey {
            public_key_openssh,
            pending_encrypted_key: None,
        })
    }
}

/// Simple in-memory key registry for tests or static single-tenant setups.
#[derive(Default)]
pub struct StaticProfileKeyProvider {
    keys: std::sync::Mutex<HashMap<String, Arc<PrivateKey>>>,
}

impl StaticProfileKeyProvider {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_openssh_pem(&self, profile: &str, pem: &str) -> Result<(), SandboxError> {
        let key = PrivateKey::from_openssh(pem)
            .map_err(|e| SandboxError::InvalidInput(format!("invalid profile key: {e}")))?;
        if key.algorithm() != Algorithm::Ed25519 {
            return Err(SandboxError::InvalidInput(
                "profile SSH key must be Ed25519".into(),
            ));
        }
        self.keys
            .lock()
            .unwrap()
            .insert(profile.to_string(), Arc::new(key));
        Ok(())
    }
}

#[async_trait]
impl ProfileKeyProvider for StaticProfileKeyProvider {
    async fn private_key_for_profile(&self, profile: &str) -> Result<Arc<PrivateKey>, SandboxError> {
        self.keys
            .lock()
            .unwrap()
            .get(profile)
            .cloned()
            .ok_or_else(|| SandboxError::AuthFailed(format!("no SSH key registered for {profile}")))
    }
}

/// Configuration for the pure-Rust `russh` SSH sandbox client (`SPEC.md` §7.1).
#[derive(Clone)]
pub struct SshSandboxConfig {
    pub host: String,
    pub port: u16,
    /// Exact pinned host public key (`ssh-ed25519 AAAA...`).
    pub pinned_host_public_key: String,
    pub control_username: String,
    /// OpenSSH PEM Ed25519 private key for `petunia-control` (redacted in `Debug`).
    pub control_private_key_openssh: String,
    pub connect_timeout: Duration,
    pub control_timeout: Duration,
    /// When `true`, forces legacy single-line `put`/`get` even if server advertises `chunked: true`.
    pub force_legacy_protocol: bool,
}

impl fmt::Debug for SshSandboxConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshSandboxConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("control_username", &self.control_username)
            .field("control_private_key_openssh", &"[REDACTED]")
            .field("connect_timeout", &self.connect_timeout)
            .field("control_timeout", &self.control_timeout)
            .field("force_legacy_protocol", &self.force_legacy_protocol)
            .finish()
    }
}

/// Fail-closed Ed25519 host-key pinning handler (`GHSA-2g9f-8rqf-xc75` rekey-safe).
struct PinHandler {
    pinned: PublicKey,
}

impl PinHandler {
    fn matches_pinned(&self, presented: &PublicKeyOrCertificate) -> bool {
        matches!(
            presented,
            PublicKeyOrCertificate::PublicKey { key, .. }
                if key.algorithm() == Algorithm::Ed25519
                    && key.key_data() == self.pinned.key_data()
        )
    }

    fn verify_rekey(
        &self,
        previous: &PublicKeyOrCertificate,
        presented: &PublicKeyOrCertificate,
    ) -> bool {
        presented == previous && self.matches_pinned(presented)
    }
}

impl client::Handler for PinHandler {
    type Error = russh::Error;

    async fn check_server_key(
        &mut self,
        server_public_key: &PublicKeyOrCertificate,
    ) -> Result<bool, Self::Error> {
        Ok(self.matches_pinned(server_public_key))
    }

    async fn check_server_key_rekey(
        &mut self,
        server_key: RekeyServerKey<'_>,
    ) -> Result<bool, Self::Error> {
        Ok(self.verify_rekey(server_key.previous, server_key.presented))
    }
}

#[derive(Debug, Clone)]
struct ControlCaps {
    protocol: String,
    supports_chunked: bool,
    supports_prune: bool,
    max_raw_bytes: u64,
}

struct PooledSession {
    handle: Arc<Handle<PinHandler>>,
    last_used: Instant,
}

/// Pure-Rust `russh 0.67.1` SSH sandbox backend with pinned Ed25519 host key,
/// separate control vs. per-profile exec pools, 1 MiB streaming chunked transfers
/// with automatic legacy fallback, and fail-closed isolation.
pub struct SshSandboxBackend {
    host: String,
    port: u16,
    pinned_host_key: PublicKey,
    control_username: String,
    control_private_key: Arc<PrivateKey>,
    connect_timeout: Duration,
    control_timeout: Duration,
    force_legacy_protocol: bool,
    profile_keys: Arc<dyn ProfileKeyProvider>,
    /// Dedicated control session pool (never shared with employee exec connections).
    control_session: Mutex<Option<PooledSession>>,
    control_caps: Mutex<Option<ControlCaps>>,
    /// Per-profile employee exec session pool.
    exec_sessions: Mutex<HashMap<String, PooledSession>>,
    /// Profiles already provisioned on the current sandbox control session.
    provisioned_profiles: Mutex<std::collections::HashSet<String>>,
}

impl SshSandboxBackend {
    pub fn new(
        cfg: SshSandboxConfig,
        profile_keys: Arc<dyn ProfileKeyProvider>,
    ) -> Result<Self, SandboxError> {
        let pinned_host_key: PublicKey = cfg
            .pinned_host_public_key
            .trim()
            .parse()
            .map_err(|e| SandboxError::InvalidInput(format!("invalid pinned host key: {e}")))?;
        if pinned_host_key.algorithm() != Algorithm::Ed25519 {
            return Err(SandboxError::InvalidInput(
                "pinned sandbox host key must be Ed25519".into(),
            ));
        }
        let control_private_key = PrivateKey::from_openssh(&cfg.control_private_key_openssh)
            .map_err(|e| {
                SandboxError::InvalidInput(format!("invalid control SSH private key: {e}"))
            })?;
        if control_private_key.algorithm() != Algorithm::Ed25519 {
            return Err(SandboxError::InvalidInput(
                "control SSH private key must be Ed25519".into(),
            ));
        }

        Ok(Self {
            host: cfg.host,
            port: cfg.port,
            pinned_host_key,
            control_username: cfg.control_username,
            control_private_key: Arc::new(control_private_key),
            connect_timeout: cfg.connect_timeout,
            control_timeout: cfg.control_timeout,
            force_legacy_protocol: cfg.force_legacy_protocol,
            profile_keys,
            control_session: Mutex::new(None),
            control_caps: Mutex::new(None),
            exec_sessions: Mutex::new(HashMap::new()),
            provisioned_profiles: Mutex::new(std::collections::HashSet::new()),
        })
    }

    async fn ensure_profile_provisioned(&self, profile: &str) -> Result<(), SandboxError> {
        if self.provisioned_profiles.lock().await.contains(profile) {
            return Ok(());
        }
        let key = self.profile_keys.private_key_for_profile(profile).await?;
        let pub_key = key
            .public_key()
            .to_openssh()
            .map_err(|e| SandboxError::InvalidInput(format!("failed to serialize Ed25519 public key: {e}")))?;
        self.provision(profile, &pub_key).await?;
        Ok(())
    }

    fn russh_client_config() -> Arc<client::Config> {
        let mut cfg = client::Config::default();
        cfg.keepalive_interval = Some(Duration::from_secs(20));
        cfg.keepalive_max = 3;
        cfg.nodelay = true;
        cfg.max_channels = 64;
        Arc::new(cfg)
    }

    async fn connect_and_auth(
        &self,
        username: &str,
        key: Arc<PrivateKey>,
    ) -> Result<Arc<Handle<PinHandler>>, SandboxError> {
        let handler = PinHandler {
            pinned: self.pinned_host_key.clone(),
        };
        let mut handle = tokio::time::timeout(
            self.connect_timeout,
            client::connect(
                Self::russh_client_config(),
                (self.host.as_str(), self.port),
                handler,
            ),
        )
        .await
        .map_err(|_| SandboxError::Unavailable("SSH connect timed out".into()))?
        .map_err(|e| match e {
            russh::Error::UnknownKey => {
                SandboxError::HostKeyRejected("server host key did not match pinned Ed25519 key".into())
            }
            other => SandboxError::Unavailable(format!("SSH connect failed: {other}")),
        })?;

        let auth = tokio::time::timeout(
            self.connect_timeout,
            handle.authenticate_publickey(username, PrivateKeyWithHashAlg::new(key, None)),
        )
        .await
        .map_err(|_| SandboxError::Unavailable("SSH authentication timed out".into()))?
        .map_err(|e| SandboxError::Unavailable(format!("SSH authentication error: {e}")))?;

        if !auth.success() {
            return Err(SandboxError::AuthFailed(username.to_string()));
        }

        Ok(Arc::new(handle))
    }

    async fn get_control_handle(&self) -> Result<Arc<Handle<PinHandler>>, SandboxError> {
        {
            let mut guard = self.control_session.lock().await;
            if let Some(sess) = guard.as_mut() {
                if !sess.handle.is_closed() && sess.last_used.elapsed() < IDLE_SESSION_TTL {
                    sess.last_used = Instant::now();
                    return Ok(sess.handle.clone());
                }
                *guard = None;
            }
        }
        let handle = self
            .connect_and_auth(&self.control_username, self.control_private_key.clone())
            .await?;
        let mut guard = self.control_session.lock().await;
        *guard = Some(PooledSession {
            handle: handle.clone(),
            last_used: Instant::now(),
        });
        Ok(handle)
    }

    async fn evict_control_handle(&self) {
        let mut guard = self.control_session.lock().await;
        *guard = None;
    }

    async fn get_exec_handle(&self, profile: &str) -> Result<Arc<Handle<PinHandler>>, SandboxError> {
        {
            let mut guard = self.exec_sessions.lock().await;
            if let Some(sess) = guard.get_mut(profile) {
                if !sess.handle.is_closed() && sess.last_used.elapsed() < IDLE_SESSION_TTL {
                    sess.last_used = Instant::now();
                    return Ok(sess.handle.clone());
                }
                guard.remove(profile);
            }
        }
        let key = self.profile_keys.private_key_for_profile(profile).await?;
        let handle = self.connect_and_auth(profile, key).await?;
        let mut guard = self.exec_sessions.lock().await;
        guard.insert(
            profile.to_string(),
            PooledSession {
                handle: handle.clone(),
                last_used: Instant::now(),
            },
        );
        Ok(handle)
    }

    async fn evict_exec_handle(&self, profile: &str) {
        let mut guard = self.exec_sessions.lock().await;
        guard.remove(profile);
    }

    /// Runs one single-line request/response against `petunia-control` (`ForceCommand` ignores cmd).
    async fn control_single_rpc(
        &self,
        request_line: Vec<u8>,
        max_resp_bytes: usize,
    ) -> Result<Value, SandboxError> {
        let handle = self.get_control_handle().await?;
        let res = tokio::time::timeout(
            self.control_timeout,
            self.run_control_single_rpc(&handle, request_line, max_resp_bytes),
        )
        .await;

        match res {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(e)) => {
                if matches!(e, SandboxError::Unavailable(_)) {
                    self.evict_control_handle().await;
                }
                Err(e)
            }
            Err(_) => {
                self.evict_control_handle().await;
                Err(SandboxError::Timeout)
            }
        }
    }

    async fn run_control_single_rpc(
        &self,
        handle: &Handle<PinHandler>,
        mut request_line: Vec<u8>,
        max_resp_bytes: usize,
    ) -> Result<Value, SandboxError> {
        if !request_line.ends_with(b"\n") {
            request_line.push(b'\n');
        }
        let channel = handle
            .channel_open_session()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("open control channel failed: {e}")))?;
        channel
            .exec(true, "control")
            .await
            .map_err(|e| SandboxError::Unavailable(format!("control exec failed: {e}")))?;

        let (mut read_half, write_half) = channel.split();

        let write_fut = async move {
            for chunk in request_line.chunks(32 * 1024) {
                write_half
                    .data_bytes(chunk.to_vec())
                    .await
                    .map_err(|e| SandboxError::Unavailable(format!("control stdin write failed: {e}")))?;
            }
            write_half
                .eof()
                .await
                .map_err(|e| SandboxError::Unavailable(format!("control stdin eof failed: {e}")))?;
            Ok::<_, SandboxError>(write_half)
        };

        let read_fut = async move {
            let mut stdout = Vec::new();
            let mut overflowed = false;
            while let Some(msg) = read_half.wait().await {
                match msg {
                    ChannelMsg::Data { data } => {
                        if !overflowed {
                            if stdout.len() + data.len() > max_resp_bytes {
                                overflowed = true;
                            } else {
                                stdout.extend_from_slice(&data);
                            }
                        }
                    }
                    ChannelMsg::ExtendedData { .. } => {
                        // Drain stderr so window refills cleanly; ignore diagnostic noise.
                    }
                    ChannelMsg::Eof | ChannelMsg::Close => break,
                    _ => {}
                }
            }
            if overflowed {
                return Err(SandboxError::RemoteError(
                    "control response exceeded maximum allowed bytes".into(),
                ));
            }
            Ok::<_, SandboxError>(stdout)
        };

        let (_write_half, stdout) = tokio::try_join!(write_fut, read_fut)?;
        let line = String::from_utf8(stdout)
            .map_err(|_| SandboxError::RemoteError("control returned non-UTF-8 output".into()))?;
        let first_line = line.lines().next().unwrap_or("").trim();
        let val: Value = serde_json::from_str(first_line)
            .map_err(|e| SandboxError::RemoteError(format!("invalid control JSON: {e}")))?;
        Ok(val)
    }

    async fn ensure_control_caps(&self) -> Result<ControlCaps, SandboxError> {
        if let Some(cached) = self.control_caps.lock().await.clone() {
            return Ok(cached);
        }
        let req = serde_json::to_vec(&json!({"action": "hello"}))
            .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        let val = self
            .control_single_rpc(req, MAX_CHUNK_CONTROL_LINE_BYTES)
            .await?;

        let caps = if val.get("ok").and_then(Value::as_bool) == Some(true) {
            ControlCaps {
                protocol: val
                    .get("protocol")
                    .and_then(Value::as_str)
                    .unwrap_or("petunia-sandbox-control-v2")
                    .to_string(),
                supports_chunked: !self.force_legacy_protocol
                    && val.get("chunked").and_then(Value::as_bool).unwrap_or(false),
                supports_prune: val.get("prune").and_then(Value::as_bool).unwrap_or(false),
                max_raw_bytes: val
                    .get("max_raw")
                    .and_then(Value::as_u64)
                    .unwrap_or(MAX_ARTIFACT_BYTES as u64),
            }
        } else {
            // Legacy petunia-hermes-sandbox rejects `hello` with ok=false -> fall back seamlessly!
            debug!("sandbox control did not advertise v2 hello; enabling legacy protocol fallback");
            ControlCaps {
                protocol: "petunia-sandbox-control-legacy-v1".to_string(),
                supports_chunked: false,
                supports_prune: false,
                max_raw_bytes: MAX_ARTIFACT_BYTES as u64,
            }
        };

        *self.control_caps.lock().await = Some(caps.clone());
        Ok(caps)
    }

    async fn read_ndjson_line(
        read_half: &mut russh::ChannelReadHalf,
        buf: &mut Vec<u8>,
        max_line_bytes: usize,
    ) -> Result<Option<Value>, SandboxError> {
        loop {
            if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                let line = std::str::from_utf8(&line_bytes).map_err(|_| {
                    SandboxError::RemoteError("control stream emitted non-UTF-8 line".into())
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed).map_err(|e| {
                    SandboxError::RemoteError(format!("invalid control NDJSON line: {e}"))
                })?;
                return Ok(Some(val));
            }
            match read_half.wait().await {
                Some(ChannelMsg::Data { data }) => {
                    if buf.len() + data.len() > max_line_bytes {
                        return Err(SandboxError::RemoteError(
                            "control NDJSON line exceeded safety bound".into(),
                        ));
                    }
                    buf.extend_from_slice(&data);
                }
                Some(ChannelMsg::ExtendedData { .. }) => {}
                Some(ChannelMsg::Eof | ChannelMsg::Close) | None => {
                    if buf.is_empty() {
                        return Ok(None);
                    }
                    let line = std::str::from_utf8(buf).map_err(|_| {
                        SandboxError::RemoteError("control stream emitted non-UTF-8 tail".into())
                    })?;
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        buf.clear();
                        return Ok(None);
                    }
                    let val: Value = serde_json::from_str(trimmed).map_err(|e| {
                        SandboxError::RemoteError(format!("invalid control NDJSON tail: {e}"))
                    })?;
                    buf.clear();
                    return Ok(Some(val));
                }
                _ => {}
            }
        }
    }

    async fn put_chunked<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        declared_size: Option<u64>,
        mut reader: BoxAsyncRead<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        let handle = self.get_control_handle().await?;
        let channel = handle
            .channel_open_session()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("open control channel failed: {e}")))?;
        channel
            .exec(true, "control")
            .await
            .map_err(|e| SandboxError::Unavailable(format!("control exec failed: {e}")))?;
        let (mut read_half, write_half) = channel.split();
        let mut line_buf = Vec::new();

        // 1. Send `put_begin` and await server `ready: true`.
        let mut begin_obj = json!({
            "action": "put_begin",
            "profile": profile,
            "relative_path": relative_path,
        });
        if let Some(sz) = declared_size {
            begin_obj["size"] = json!(sz);
        }
        let mut begin_line = serde_json::to_vec(&begin_obj)
            .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        begin_line.push(b'\n');
        write_half
            .data_bytes(begin_line)
            .await
            .map_err(|e| SandboxError::Unavailable(format!("put_begin write failed: {e}")))?;

        let ready = Self::read_ndjson_line(&mut read_half, &mut line_buf, MAX_CHUNK_CONTROL_LINE_BYTES)
            .await?
            .ok_or_else(|| SandboxError::RemoteError("unexpected EOF awaiting put_begin ready".into()))?;
        if ready.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = ready
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("put_begin rejected");
            return Err(SandboxError::RemoteError(msg.to_string()));
        }

        // 2. Stream 1 MiB raw chunks concurrently while draining read_half in case the server
        // rejects early (preventing SSH window deadlock!).
        let write_stream = async {
            let mut raw_buf = vec![0u8; STREAM_CHUNK_BYTES];
            let mut hasher = Sha256::new();
            let mut total: u64 = 0;
            let mut seq: u64 = 0;

            loop {
                let mut filled = 0usize;
                while filled < STREAM_CHUNK_BYTES {
                    let n = reader.read(&mut raw_buf[filled..]).await?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled == 0 {
                    break;
                }
                total += filled as u64;
                if total > MAX_ARTIFACT_BYTES as u64 {
                    return Err(SandboxError::InvalidInput(
                        "artifact exceeds 128 MiB limit".into(),
                    ));
                }
                hasher.update(&raw_buf[..filled]);
                let b64 = base64::engine::general_purpose::STANDARD.encode(&raw_buf[..filled]);
                let mut frame = serde_json::to_vec(&json!({
                    "action": "put_chunk",
                    "seq": seq,
                    "data_base64": b64,
                }))
                .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
                frame.push(b'\n');
                for slice in frame.chunks(32 * 1024) {
                    write_half.data_bytes(slice.to_vec()).await.map_err(|e| {
                        SandboxError::Unavailable(format!("put_chunk write failed: {e}"))
                    })?;
                }
                seq += 1;
            }

            let digest = hex::encode(hasher.finalize());
            let mut end_frame = serde_json::to_vec(&json!({
                "action": "put_end",
                "size": total,
                "sha256": digest,
            }))
            .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
            end_frame.push(b'\n');
            write_half
                .data_bytes(end_frame)
                .await
                .map_err(|e| SandboxError::Unavailable(format!("put_end write failed: {e}")))?;
            write_half
                .eof()
                .await
                .map_err(|e| SandboxError::Unavailable(format!("put_end eof failed: {e}")))?;
            Ok::<(u64, String), SandboxError>((total, digest))
        };

        let read_final = async {
            let final_msg = Self::read_ndjson_line(
                &mut read_half,
                &mut line_buf,
                MAX_CHUNK_CONTROL_LINE_BYTES,
            )
            .await?;
            // Drain any remaining EOF/Close cleanly so channel tears down without leaking window.
            while let Some(msg) = read_half.wait().await {
                if matches!(msg, ChannelMsg::Eof | ChannelMsg::Close) {
                    break;
                }
            }
            if let Some(ref resp) = final_msg
                && resp.get("ok").and_then(Value::as_bool) != Some(true)
            {
                let msg = resp
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("chunked upload rejected");
                return Err(SandboxError::RemoteError(msg.to_string()));
            }
            Ok::<Option<Value>, SandboxError>(final_msg)
        };

        let ((sent_size, sent_sha), final_opt) = tokio::try_join!(write_stream, read_final)?;
        let resp = final_opt
            .ok_or_else(|| SandboxError::RemoteError("unexpected EOF awaiting put_end response".into()))?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("chunked upload failed");
            return Err(SandboxError::RemoteError(msg.to_string()));
        }
        let remote_sha = resp
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let remote_size = resp.get("size").and_then(Value::as_u64).unwrap_or(0);
        if remote_size != sent_size || !remote_sha.eq_ignore_ascii_case(&sent_sha) {
            return Err(SandboxError::Integrity(format!(
                "sandbox reported size/sha mismatch ({remote_size}/{remote_sha} vs {sent_size}/{sent_sha})"
            )));
        }

        Ok(ArtifactMeta {
            profile: profile.to_string(),
            relative_path: relative_path.to_string(),
            path: resp
                .get("path")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("/workspaces/{profile}/{relative_path}")),
            size: remote_size,
            sha256: remote_sha,
        })
    }

    /// Streams legacy single-line JSON `put` directly onto the SSH channel in 48 KiB
    /// 3-byte-aligned chunks so peak client RAM stays O(64 KiB) even for 128 MiB artifacts!
    async fn put_legacy<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        declared_size: Option<u64>,
        mut reader: BoxAsyncRead<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        let handle = self.get_control_handle().await?;
        let channel = handle
            .channel_open_session()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("open control channel failed: {e}")))?;
        channel
            .exec(true, "control")
            .await
            .map_err(|e| SandboxError::Unavailable(format!("control exec failed: {e}")))?;
        let (mut read_half, write_half) = channel.split();

        let prof_json = serde_json::to_string(profile)
            .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        let path_json = serde_json::to_string(relative_path)
            .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        let prefix = format!(
            "{{\"action\":\"put\",\"profile\":{prof_json},\"relative_path\":{path_json},\"content_base64\":\""
        );

        let write_fut = async move {
            write_half
                .data_bytes(prefix.into_bytes())
                .await
                .map_err(|e| SandboxError::Unavailable(format!("legacy put prefix write failed: {e}")))?;

            let mut hasher = Sha256::new();
            let mut total: u64 = 0;
            let mut raw_buf = vec![0u8; 48 * 1024]; // Multiple of 3 -> zero mid-stream padding!
            let mut carry = Vec::<u8>::with_capacity(3);
            let mut b64_buf = String::with_capacity(64 * 1024);

            loop {
                let n = reader.read(&mut raw_buf).await?;
                if n == 0 {
                    break;
                }
                total += n as u64;
                if total > MAX_ARTIFACT_BYTES as u64 {
                    return Err(SandboxError::InvalidInput(
                        "artifact exceeds 128 MiB limit".into(),
                    ));
                }
                hasher.update(&raw_buf[..n]);

                let mut slice = &raw_buf[..n];
                if !carry.is_empty() {
                    let need = 3 - carry.len();
                    if slice.len() < need {
                        carry.extend_from_slice(slice);
                        continue;
                    }
                    carry.extend_from_slice(&slice[..need]);
                    b64_buf.clear();
                    base64::engine::general_purpose::STANDARD.encode_string(&carry, &mut b64_buf);
                    carry.clear();
                    write_half
                        .data_bytes(b64_buf.as_bytes().to_vec())
                        .await
                        .map_err(|e| SandboxError::Unavailable(format!("legacy put write failed: {e}")))?;
                    slice = &slice[need..];
                }

                let aligned = (slice.len() / 3) * 3;
                if aligned > 0 {
                    b64_buf.clear();
                    base64::engine::general_purpose::STANDARD
                        .encode_string(&slice[..aligned], &mut b64_buf);
                    write_half
                        .data_bytes(b64_buf.as_bytes().to_vec())
                        .await
                        .map_err(|e| SandboxError::Unavailable(format!("legacy put write failed: {e}")))?;
                }
                if aligned < slice.len() {
                    carry.extend_from_slice(&slice[aligned..]);
                }
            }

            if !carry.is_empty() {
                b64_buf.clear();
                base64::engine::general_purpose::STANDARD.encode_string(&carry, &mut b64_buf);
                write_half
                    .data_bytes(b64_buf.as_bytes().to_vec())
                    .await
                    .map_err(|e| SandboxError::Unavailable(format!("legacy put tail write failed: {e}")))?;
            }

            write_half
                .data_bytes(b"\"}\n".to_vec())
                .await
                .map_err(|e| SandboxError::Unavailable(format!("legacy put suffix write failed: {e}")))?;
            write_half
                .eof()
                .await
                .map_err(|e| SandboxError::Unavailable(format!("legacy put eof failed: {e}")))?;

            if let Some(sz) = declared_size
                && total != sz
            {
                return Err(SandboxError::Integrity(
                    "declared size does not match uploaded bytes".into(),
                ));
            }
            Ok::<(u64, String, _), SandboxError>((total, hex::encode(hasher.finalize()), write_half))
        };

        let read_fut = async move {
            let mut line_buf = Vec::new();
            let resp = Self::read_ndjson_line(
                &mut read_half,
                &mut line_buf,
                MAX_CHUNK_CONTROL_LINE_BYTES,
            )
            .await?;
            while let Some(msg) = read_half.wait().await {
                if matches!(msg, ChannelMsg::Close) {
                    break;
                }
            }
            Ok::<Option<Value>, SandboxError>(resp)
        };

        let ((expected_size, expected_sha, _wh), resp_opt) = tokio::try_join!(write_fut, read_fut)?;
        let resp = resp_opt.ok_or_else(|| {
            SandboxError::RemoteError("unexpected EOF awaiting legacy put response".into())
        })?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("legacy put failed");
            return Err(SandboxError::RemoteError(msg.to_string()));
        }
        let remote_sha = resp
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let remote_size = resp.get("size").and_then(Value::as_u64).unwrap_or(0);
        if remote_size != expected_size || !remote_sha.eq_ignore_ascii_case(&expected_sha) {
            return Err(SandboxError::Integrity(
                "legacy put size/sha mismatch".into(),
            ));
        }
        Ok(ArtifactMeta {
            profile: profile.to_string(),
            relative_path: relative_path.to_string(),
            path: resp
                .get("path")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("/workspaces/{profile}/{relative_path}")),
            size: remote_size,
            sha256: remote_sha,
        })
    }

    async fn get_chunked<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        mut writer: BoxAsyncWrite<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        let handle = self.get_control_handle().await?;
        let channel = handle
            .channel_open_session()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("open control channel failed: {e}")))?;
        channel
            .exec(true, "control")
            .await
            .map_err(|e| SandboxError::Unavailable(format!("control exec failed: {e}")))?;
        let (mut read_half, write_half) = channel.split();

        let mut req = serde_json::to_vec(&json!({
            "action": "get_begin",
            "profile": profile,
            "relative_path": relative_path,
        }))
        .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        req.push(b'\n');
        write_half
            .data_bytes(req)
            .await
            .map_err(|e| SandboxError::Unavailable(format!("get_begin write failed: {e}")))?;
        write_half
            .eof()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("get_begin eof failed: {e}")))?;

        let mut line_buf = Vec::new();
        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        let mut expected_seq: u64 = 0;
        let mut expected_size: Option<u64> = None;
        let mut path = format!("/workspaces/{profile}/{relative_path}");

        loop {
            let Some(frame) = Self::read_ndjson_line(
                &mut read_half,
                &mut line_buf,
                MAX_CHUNK_CONTROL_LINE_BYTES,
            )
            .await?
            else {
                return Err(SandboxError::RemoteError(
                    "unexpected EOF before chunked get end frame".into(),
                ));
            };
            if frame.get("ok").and_then(Value::as_bool) != Some(true) {
                let msg = frame
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("chunked get failed");
                return Err(SandboxError::RemoteError(msg.to_string()));
            }
            match frame.get("event").and_then(Value::as_str) {
                Some("meta") => {
                    expected_size = frame.get("size").and_then(Value::as_u64);
                    if let Some(p) = frame.get("path").and_then(Value::as_str) {
                        path = p.to_string();
                    }
                }
                Some("chunk") => {
                    let seq = frame.get("seq").and_then(Value::as_u64).unwrap_or(u64::MAX);
                    if seq != expected_seq {
                        return Err(SandboxError::Integrity(format!(
                            "out-of-order download chunk seq {seq} (expected {expected_seq})"
                        )));
                    }
                    expected_seq += 1;
                    let b64 = frame
                        .get("data_base64")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            SandboxError::Integrity("missing data_base64 in chunk frame".into())
                        })?;
                    let raw = base64::engine::general_purpose::STANDARD
                        .decode(b64)
                        .map_err(|e| {
                            SandboxError::Integrity(format!("invalid base64 in chunk: {e}"))
                        })?;
                    total += raw.len() as u64;
                    if total > MAX_ARTIFACT_BYTES as u64 {
                        return Err(SandboxError::Integrity(
                            "downloaded artifact exceeded 128 MiB limit".into(),
                        ));
                    }
                    hasher.update(&raw);
                    writer.write_all(&raw).await?;
                }
                Some("end") => {
                    writer.flush().await?;
                    let remote_size = frame.get("size").and_then(Value::as_u64).unwrap_or(0);
                    let remote_sha = frame
                        .get("sha256")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let computed_sha = hex::encode(hasher.finalize());
                    if remote_size != total
                        || expected_size.is_some_and(|exp| exp != total)
                        || !remote_sha.eq_ignore_ascii_case(&computed_sha)
                    {
                        return Err(SandboxError::Integrity(format!(
                            "download integrity mismatch ({remote_size}/{remote_sha} vs {total}/{computed_sha})"
                        )));
                    }
                    while let Some(msg) = read_half.wait().await {
                        if matches!(msg, ChannelMsg::Eof | ChannelMsg::Close) {
                            break;
                        }
                    }
                    return Ok(ArtifactMeta {
                        profile: profile.to_string(),
                        relative_path: relative_path.to_string(),
                        path,
                        size: total,
                        sha256: computed_sha,
                    });
                }
                other => {
                    return Err(SandboxError::RemoteError(format!(
                        "unexpected get_begin event '{other:?}'"
                    )));
                }
            }
        }
    }

    /// Streams legacy single-line JSON `get` directly from SSH frames into `writer`,
    /// decoding `content_base64` incrementally in 64 KiB base64 chunks so peak client RAM
    /// stays O(1 MiB) instead of buffering 170 MiB JSON + 128 MiB raw bytes!
    async fn get_legacy<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        mut writer: BoxAsyncWrite<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        let handle = self.get_control_handle().await?;
        let channel = handle
            .channel_open_session()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("open control channel failed: {e}")))?;
        channel
            .exec(true, "control")
            .await
            .map_err(|e| SandboxError::Unavailable(format!("control exec failed: {e}")))?;
        let (mut read_half, write_half) = channel.split();

        let mut req = serde_json::to_vec(&json!({
            "action": "get",
            "profile": profile,
            "relative_path": relative_path,
        }))
        .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        req.push(b'\n');
        write_half
            .data_bytes(req)
            .await
            .map_err(|e| SandboxError::Unavailable(format!("legacy get write failed: {e}")))?;
        write_half
            .eof()
            .await
            .map_err(|e| SandboxError::Unavailable(format!("legacy get eof failed: {e}")))?;

        // State machine scanning one JSON response line: everything outside the
        // `"content_base64": "..."` value is accumulated into `meta_json` (replacing the large
        // base64 payload with `""`), while the base64 bytes stream straight through the decoder!
        const KEY_MARKER: &[u8] = b"\"content_base64\"";
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ScanState {
            SearchingKey,
            AfterKeyWaitColon,
            AfterColonWaitQuote,
            InBase64,
            AfterBase64,
        }

        let mut state = ScanState::SearchingKey;
        let mut meta_json: Vec<u8> = Vec::with_capacity(4096);
        let mut pending: Vec<u8> = Vec::new();
        let mut b64_carry: Vec<u8> = Vec::with_capacity(64 * 1024);
        let mut decode_buf: Vec<u8> = Vec::with_capacity(64 * 1024);
        let mut hasher = Sha256::new();
        let mut total_decoded: u64 = 0;
        let mut saw_base64 = false;
        let mut total_line_bytes: usize = 0;

        while let Some(msg) = read_half.wait().await {
            match msg {
                ChannelMsg::Data { data } => {
                    let bytes = data.as_ref();
                    let line_slice = match bytes.iter().position(|&b| b == b'\n') {
                        Some(pos) => &bytes[..pos],
                        None => bytes,
                    };
                    total_line_bytes += line_slice.len();
                    if total_line_bytes > MAX_CONTROL_LINE_BYTES {
                        return Err(SandboxError::RemoteError(
                            "legacy get response exceeded maximum size".into(),
                        ));
                    }
                    pending.extend_from_slice(line_slice);

                    loop {
                        match state {
                            ScanState::SearchingKey => {
                                if let Some(pos) = pending
                                    .windows(KEY_MARKER.len())
                                    .position(|w| w == KEY_MARKER)
                                {
                                    meta_json.extend_from_slice(&pending[..pos + KEY_MARKER.len()]);
                                    pending.drain(..pos + KEY_MARKER.len());
                                    state = ScanState::AfterKeyWaitColon;
                                } else if pending.len() > KEY_MARKER.len() {
                                    let flush_len = pending.len() - KEY_MARKER.len();
                                    if meta_json.len() + flush_len > MAX_CHUNK_CONTROL_LINE_BYTES {
                                        return Err(SandboxError::RemoteError(
                                            "legacy get metadata exceeded limit".into(),
                                        ));
                                    }
                                    meta_json.extend_from_slice(&pending[..flush_len]);
                                    pending.drain(..flush_len);
                                    break;
                                } else {
                                    break;
                                }
                            }
                            ScanState::AfterKeyWaitColon => {
                                if let Some(pos) = pending.iter().position(|&b| b == b':') {
                                    meta_json.extend_from_slice(&pending[..=pos]);
                                    pending.drain(..=pos);
                                    state = ScanState::AfterColonWaitQuote;
                                } else {
                                    break;
                                }
                            }
                            ScanState::AfterColonWaitQuote => {
                                if let Some(pos) = pending.iter().position(|&b| b == b'"') {
                                    meta_json.extend_from_slice(&pending[..=pos]);
                                    pending.drain(..=pos);
                                    saw_base64 = true;
                                    state = ScanState::InBase64;
                                } else {
                                    break;
                                }
                            }
                            ScanState::InBase64 => {
                                let close_pos = pending.iter().position(|&b| b == b'"');
                                let take_len = close_pos.unwrap_or(pending.len());
                                b64_carry.extend_from_slice(&pending[..take_len]);
                                pending.drain(..take_len);

                                let decodable = if close_pos.is_some() {
                                    b64_carry.len()
                                } else {
                                    (b64_carry.len() / 4) * 4
                                };
                                if decodable > 0 {
                                    decode_buf.clear();
                                    base64::engine::general_purpose::STANDARD
                                        .decode_vec(&b64_carry[..decodable], &mut decode_buf)
                                        .map_err(|e| {
                                            SandboxError::Integrity(format!(
                                                "invalid base64 in legacy get: {e}"
                                            ))
                                        })?;
                                    b64_carry.drain(..decodable);
                                    total_decoded += decode_buf.len() as u64;
                                    if total_decoded > MAX_ARTIFACT_BYTES as u64 {
                                        return Err(SandboxError::Integrity(
                                            "downloaded artifact exceeded 128 MiB limit".into(),
                                        ));
                                    }
                                    hasher.update(&decode_buf);
                                    writer.write_all(&decode_buf).await?;
                                }
                                if close_pos.is_some() {
                                    // Consume closing quote and append `"` to meta_json.
                                    pending.drain(..1);
                                    meta_json.push(b'"');
                                    state = ScanState::AfterBase64;
                                } else {
                                    break;
                                }
                            }
                            ScanState::AfterBase64 => {
                                if meta_json.len() + pending.len() > MAX_CHUNK_CONTROL_LINE_BYTES {
                                    return Err(SandboxError::RemoteError(
                                        "legacy get trailing metadata exceeded limit".into(),
                                    ));
                                }
                                meta_json.extend_from_slice(&pending);
                                pending.clear();
                                break;
                            }
                        }
                    }

                    if bytes.contains(&b'\n') {
                        break;
                    }
                }
                ChannelMsg::Close => break,
                _ => {}
            }
        }
        if !pending.is_empty() && state != ScanState::InBase64 {
            meta_json.extend_from_slice(&pending);
        }
        while let Some(msg) = read_half.wait().await {
            if matches!(msg, ChannelMsg::Close) {
                break;
            }
        }

        let resp: Value = serde_json::from_slice(&meta_json).map_err(|e| {
            SandboxError::RemoteError(format!("invalid JSON in legacy get response: {e}"))
        })?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("legacy get failed");
            return Err(SandboxError::RemoteError(msg.to_string()));
        }
        if !saw_base64 {
            return Err(SandboxError::Integrity(
                "missing content_base64 in legacy get".into(),
            ));
        }
        let computed_sha = hex::encode(hasher.finalize());
        let remote_size = resp.get("size").and_then(Value::as_u64).unwrap_or(0);
        let remote_sha = resp
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if total_decoded != remote_size || !remote_sha.eq_ignore_ascii_case(&computed_sha) {
            return Err(SandboxError::Integrity("legacy get integrity mismatch".into()));
        }
        writer.flush().await?;
        Ok(ArtifactMeta {
            profile: profile.to_string(),
            relative_path: relative_path.to_string(),
            path: resp
                .get("path")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("/workspaces/{profile}/{relative_path}")),
            size: remote_size,
            sha256: computed_sha,
        })
    }
}

#[async_trait]
impl SandboxBackend for SshSandboxBackend {
    async fn provision(
        &self,
        profile: &str,
        public_key: &str,
    ) -> Result<ProvisionedWorkspace, SandboxError> {
        validate_profile_name(profile)?;
        let req = serde_json::to_vec(&json!({
            "action": "provision",
            "profile": profile,
            "public_key": public_key,
        }))
        .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;

        let resp = self
            .control_single_rpc(req, MAX_CHUNK_CONTROL_LINE_BYTES)
            .await?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("provision failed");
            return Err(SandboxError::RemoteError(msg.to_string()));
        }
        self.provisioned_profiles
            .lock()
            .await
            .insert(profile.to_string());
        Ok(ProvisionedWorkspace {
            profile: resp
                .get("profile")
                .and_then(Value::as_str)
                .unwrap_or(profile)
                .to_string(),
            username: resp
                .get("username")
                .and_then(Value::as_str)
                .unwrap_or(profile)
                .to_string(),
            workspace: resp
                .get("workspace")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("/workspaces/{profile}")),
        })
    }

    async fn exec_stream(
        &self,
        profile: &str,
        req: ExecRequest,
        cancel: CancellationToken,
    ) -> Result<ExecResult, SandboxError> {
        validate_profile_name(profile)?;
        if cancel.is_cancelled() {
            return Err(SandboxError::Cancelled);
        }

        self.ensure_profile_provisioned(profile).await?;
        let handle = match self.get_exec_handle(profile).await {
            Ok(h) => h,
            Err(SandboxError::AuthFailed(_) | SandboxError::Unavailable(_)) => {
                // Sandbox container may have restarted; invalidate cache, re-provision once, and retry!
                self.provisioned_profiles.lock().await.remove(profile);
                self.evict_exec_handle(profile).await;
                self.ensure_profile_provisioned(profile).await?;
                self.get_exec_handle(profile).await?
            }
            Err(e) => return Err(e),
        };
        let channel = match handle.channel_open_session().await {
            Ok(ch) => ch,
            Err(e) => {
                self.evict_exec_handle(profile).await;
                return Err(SandboxError::Unavailable(format!(
                    "open exec channel failed: {e}"
                )));
            }
        };

        if let Err(e) = channel.exec(true, req.command.as_bytes()).await {
            self.evict_exec_handle(profile).await;
            return Err(SandboxError::Unavailable(format!("exec request failed: {e}")));
        }

        let (mut read_half, write_half) = channel.split();
        let stdin_bytes = req.stdin.unwrap_or_default();
        let max_out = req.max_stdout_bytes;
        let max_err = req.max_stderr_bytes;

        let exec_future = async move {
            let write_task = async {
                for chunk in stdin_bytes.chunks(32 * 1024) {
                    write_half.data_bytes(chunk.to_vec()).await.map_err(|e| {
                        SandboxError::Unavailable(format!("exec stdin write failed: {e}"))
                    })?;
                }
                let _ = write_half.eof().await;
                Ok::<_, SandboxError>(write_half)
            };

            let read_task = async {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                let mut stdout_truncated = false;
                let mut stderr_truncated = false;
                let mut exit_code: Option<i32> = None;

                // Always drain until Eof/Close even after ExitStatus arrives so trailing stdout/stderr
                // bytes are never dropped and russh 0.67.1 receive window always refills!
                while let Some(msg) = read_half.wait().await {
                    match msg {
                        ChannelMsg::Data { data } => {
                            if stdout.len() < max_out {
                                let take = (max_out - stdout.len()).min(data.len());
                                stdout.extend_from_slice(&data[..take]);
                                if take < data.len() {
                                    stdout_truncated = true;
                                }
                            } else {
                                stdout_truncated = true;
                            }
                        }
                        ChannelMsg::ExtendedData { data, ext } => {
                            if ext == 1 {
                                if stderr.len() < max_err {
                                    let take = (max_err - stderr.len()).min(data.len());
                                    stderr.extend_from_slice(&data[..take]);
                                    if take < data.len() {
                                        stderr_truncated = true;
                                    }
                                } else {
                                    stderr_truncated = true;
                                }
                            }
                        }
                        ChannelMsg::ExitStatus { exit_status } => {
                            exit_code = Some(exit_status as i32);
                        }
                        ChannelMsg::ExitSignal { .. } => {
                            if exit_code.is_none() {
                                exit_code = Some(137);
                            }
                        }
                        ChannelMsg::Failure => {
                            return Err(SandboxError::RemoteError(
                                "SSH server rejected exec request".into(),
                            ));
                        }
                        ChannelMsg::Eof => {
                            // OpenSSH sends Eof BEFORE ExitStatus and Close; keep draining
                            // until Close so ExitStatus is always captured!
                        }
                        ChannelMsg::Close => break,
                        _ => {}
                    }
                }

                Ok::<_, SandboxError>(ExecResult {
                    exit_code: exit_code.unwrap_or(-1),
                    stdout,
                    stderr,
                    stdout_truncated,
                    stderr_truncated,
                    timed_out: false,
                    cancelled: false,
                })
            };

            let (_wh, res) = tokio::try_join!(write_task, read_task)?;
            Ok::<ExecResult, SandboxError>(res)
        };

        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                // Evict session on cancel so cancelled outbound window credits cannot poison reuse.
                self.evict_exec_handle(profile).await;
                return Err(SandboxError::Cancelled);
            }
            timed = tokio::time::timeout(req.timeout, exec_future) => {
                match timed {
                    Ok(Ok(res)) => Ok(res),
                    Ok(Err(e)) => {
                        if matches!(e, SandboxError::Unavailable(_)) {
                            self.evict_exec_handle(profile).await;
                        }
                        Err(e)
                    }
                    Err(_) => {
                        warn!(profile = %profile, "sandbox exec timed out; evicting SSH session");
                        self.evict_exec_handle(profile).await;
                        Err(SandboxError::Timeout)
                    }
                }
            }
        };

        result
    }

    async fn put_reader<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        declared_size: Option<u64>,
        reader: BoxAsyncRead<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        validate_profile_name(profile)?;
        validate_relative_path(relative_path)?;
        if let Some(sz) = declared_size
            && sz > MAX_ARTIFACT_BYTES as u64
        {
            return Err(SandboxError::InvalidInput(
                "artifact exceeds 128 MiB limit".into(),
            ));
        }

        self.ensure_profile_provisioned(profile).await?;
        let caps = self.ensure_control_caps().await?;
        let res = if caps.supports_chunked {
            tokio::time::timeout(
                self.control_timeout,
                self.put_chunked(profile, relative_path, declared_size, reader),
            )
            .await
            .map_err(|_| SandboxError::Timeout)?
        } else {
            self.put_legacy(profile, relative_path, declared_size, reader)
                .await
        };

        if matches!(
            res,
            Err(SandboxError::Unavailable(_) | SandboxError::Timeout)
        ) {
            self.evict_control_handle().await;
        }
        res
    }

    async fn get_to_writer<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        writer: BoxAsyncWrite<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        validate_profile_name(profile)?;
        validate_relative_path(relative_path)?;

        self.ensure_profile_provisioned(profile).await?;
        let caps = self.ensure_control_caps().await?;
        let res = if caps.supports_chunked {
            tokio::time::timeout(
                self.control_timeout,
                self.get_chunked(profile, relative_path, writer),
            )
            .await
            .map_err(|_| SandboxError::Timeout)?
        } else {
            self.get_legacy(profile, relative_path, writer).await
        };

        if matches!(
            res,
            Err(SandboxError::Unavailable(_) | SandboxError::Timeout)
        ) {
            self.evict_control_handle().await;
        }
        res
    }

    async fn prune(
        &self,
        profile: &str,
        policy: PrunePolicy,
    ) -> Result<PruneReport, SandboxError> {
        validate_profile_name(profile)?;
        let caps = self.ensure_control_caps().await?;
        if !caps.supports_prune {
            return Ok(PruneReport {
                profile: profile.to_string(),
                removed_tokens: 0,
                removed_tmp: 0,
                removed_inputs: 0,
            });
        }
        let req = serde_json::to_vec(&json!({
            "action": "prune",
            "profile": profile,
            "token_ttl_secs": policy.token_ttl_secs,
            "tmp_ttl_secs": policy.tmp_ttl_secs,
            "inputs_ttl_secs": policy.inputs_ttl_secs,
        }))
        .map_err(|e| SandboxError::InvalidInput(e.to_string()))?;
        let resp = self
            .control_single_rpc(req, MAX_CHUNK_CONTROL_LINE_BYTES)
            .await?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("prune failed");
            return Err(SandboxError::RemoteError(msg.to_string()));
        }
        Ok(PruneReport {
            profile: profile.to_string(),
            removed_tokens: resp
                .get("removed_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            removed_tmp: resp
                .get("removed_tmp")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            removed_inputs: resp
                .get("removed_inputs")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        })
    }

    async fn health(&self) -> Result<SandboxHealth, SandboxError> {
        let caps = self.ensure_control_caps().await?;
        Ok(SandboxHealth {
            reachable: true,
            protocol: caps.protocol,
            supports_chunked: caps.supports_chunked,
            supports_prune: caps.supports_prune,
            max_raw_bytes: caps.max_raw_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use russh::client::Handler;

    #[tokio::test]
    async fn pin_handler_rejects_wrong_key_and_swapped_rekey() {
        let kp_a = Ed25519Keypair::generate().unwrap();
        let kp_b = Ed25519Keypair::generate().unwrap();
        let pub_a: PublicKey = kp_a.public_key_openssh.parse().unwrap();
        let pub_b: PublicKey = kp_b.public_key_openssh.parse().unwrap();

        let mut handler = PinHandler {
            pinned: pub_a.clone(),
        };
        let pres_a = PublicKeyOrCertificate::PublicKey {
            key: pub_a,
            hash_alg: None,
        };
        let pres_b = PublicKeyOrCertificate::PublicKey {
            key: pub_b,
            hash_alg: None,
        };

        assert!(handler.check_server_key(&pres_a).await.unwrap());
        assert!(!handler.check_server_key(&pres_b).await.unwrap());
        assert!(handler.verify_rekey(&pres_a, &pres_a));
        assert!(
            !handler.verify_rekey(&pres_a, &pres_b),
            "GHSA-2g9f-8rqf-xc75: changed server host key on rekey MUST be rejected"
        );
    }
}
