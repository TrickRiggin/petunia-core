// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    validate_profile_name, validate_relative_path, ArtifactMeta, BoxAsyncRead, BoxAsyncWrite,
    ExecRequest, ExecResult, PrunePolicy, PruneReport, ProvisionedWorkspace, SandboxBackend,
    SandboxError, SandboxHealth, MAX_ARTIFACT_BYTES,
};
use async_trait::async_trait;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

type ExecHandler =
    Arc<dyn Fn(&str, &ExecRequest) -> Result<ExecResult, SandboxError> + Send + Sync>;

#[derive(Default)]
struct MockState {
    profiles: HashMap<String, String>,
    files: HashMap<(String, String), Vec<u8>>,
    commands: Vec<(String, String)>,
    unavailable: bool,
}

/// In-memory isolated sandbox backend for fast unit & engine integration tests.
#[derive(Clone, Default)]
pub struct MockSandboxBackend {
    state: Arc<Mutex<MockState>>,
    exec_handler: Option<ExecHandler>,
}

impl MockSandboxBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_exec_handler(
        mut self,
        f: impl Fn(&str, &ExecRequest) -> Result<ExecResult, SandboxError> + Send + Sync + 'static,
    ) -> Self {
        self.exec_handler = Some(Arc::new(f));
        self
    }

    pub fn set_unavailable(&self, unavailable: bool) {
        self.state.lock().unwrap().unavailable = unavailable;
    }

    pub fn recorded_commands(&self) -> Vec<(String, String)> {
        self.state.lock().unwrap().commands.clone()
    }

    pub fn provisioned_profiles(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .state
            .lock()
            .unwrap()
            .profiles
            .keys()
            .cloned()
            .collect();
        out.sort();
        out
    }

    pub fn list_files(&self, profile: &str, prefix: Option<&str>) -> Vec<String> {
        let st = self.state.lock().unwrap();
        let mut out: Vec<String> = st
            .files
            .keys()
            .filter(|(p, rel)| {
                p == profile && prefix.is_none_or(|pref| rel.starts_with(pref))
            })
            .map(|(_, rel)| rel.clone())
            .collect();
        out.sort();
        out
    }
}

#[async_trait]
impl SandboxBackend for MockSandboxBackend {
    async fn provision(
        &self,
        profile: &str,
        public_key: &str,
    ) -> Result<ProvisionedWorkspace, SandboxError> {
        validate_profile_name(profile)?;
        let mut st = self.state.lock().unwrap();
        if st.unavailable {
            return Err(SandboxError::Unavailable("mock sandbox offline".into()));
        }
        if let Some(existing) = st.profiles.get(profile)
            && existing != public_key
        {
            return Err(SandboxError::RemoteError(
                "sandbox key rotation requires explicit migration".into(),
            ));
        }
        st.profiles.insert(profile.to_string(), public_key.to_string());
        Ok(ProvisionedWorkspace {
            profile: profile.to_string(),
            username: profile.to_string(),
            workspace: format!("/workspaces/{profile}"),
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
        {
            let mut st = self.state.lock().unwrap();
            if st.unavailable {
                return Err(SandboxError::Unavailable("mock sandbox offline".into()));
            }
            st.commands.push((profile.to_string(), req.command.clone()));
        }
        if let Some(handler) = &self.exec_handler {
            return handler(profile, &req);
        }
        Ok(ExecResult {
            exit_code: 0,
            stdout: format!("mock_exec:{}:{}", profile, req.command).into_bytes(),
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            timed_out: false,
            cancelled: false,
        })
    }

    async fn put_reader<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        declared_size: Option<u64>,
        mut reader: BoxAsyncRead<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        validate_profile_name(profile)?;
        validate_relative_path(relative_path)?;
        let mut data = Vec::new();
        let mut chunk = [0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut chunk).await?;
            if n == 0 {
                break;
            }
            if data.len() + n > MAX_ARTIFACT_BYTES {
                return Err(SandboxError::InvalidInput(
                    "artifact exceeds 128 MiB limit".into(),
                ));
            }
            data.extend_from_slice(&chunk[..n]);
        }
        if let Some(expected) = declared_size
            && data.len() as u64 != expected
        {
            return Err(SandboxError::Integrity(
                "declared size does not match uploaded bytes".into(),
            ));
        }
        let digest = hex::encode(Sha256::digest(&data));
        let size = data.len() as u64;
        let mut st = self.state.lock().unwrap();
        if st.unavailable {
            return Err(SandboxError::Unavailable("mock sandbox offline".into()));
        }
        let key = (profile.to_string(), relative_path.to_string());
        if let Some(existing) = st.files.get(&key) {
            if existing != &data {
                return Err(SandboxError::RemoteError(
                    "Artifact exists with different bytes.".into(),
                ));
            }
        } else {
            st.files.insert(key, data);
        }
        Ok(ArtifactMeta {
            profile: profile.to_string(),
            relative_path: relative_path.to_string(),
            path: format!("/workspaces/{profile}/{relative_path}"),
            size,
            sha256: digest,
        })
    }

    async fn get_to_writer<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        mut writer: BoxAsyncWrite<'a>,
    ) -> Result<ArtifactMeta, SandboxError> {
        validate_profile_name(profile)?;
        validate_relative_path(relative_path)?;
        let data = {
            let st = self.state.lock().unwrap();
            if st.unavailable {
                return Err(SandboxError::Unavailable("mock sandbox offline".into()));
            }
            st.files
                .get(&(profile.to_string(), relative_path.to_string()))
                .cloned()
                .ok_or_else(|| SandboxError::RemoteError("artifact not found".into()))?
        };
        let digest = hex::encode(Sha256::digest(&data));
        let size = data.len() as u64;
        writer.write_all(&data).await?;
        writer.flush().await?;
        Ok(ArtifactMeta {
            profile: profile.to_string(),
            relative_path: relative_path.to_string(),
            path: format!("/workspaces/{profile}/{relative_path}"),
            size,
            sha256: digest,
        })
    }

    async fn prune(
        &self,
        profile: &str,
        _policy: PrunePolicy,
    ) -> Result<PruneReport, SandboxError> {
        validate_profile_name(profile)?;
        let st = self.state.lock().unwrap();
        if st.unavailable {
            return Err(SandboxError::Unavailable("mock sandbox offline".into()));
        }
        Ok(PruneReport {
            profile: profile.to_string(),
            removed_tokens: 0,
            removed_tmp: 0,
            removed_inputs: 0,
        })
    }

    async fn health(&self) -> Result<SandboxHealth, SandboxError> {
        let st = self.state.lock().unwrap();
        if st.unavailable {
            return Err(SandboxError::Unavailable("mock sandbox offline".into()));
        }
        Ok(SandboxHealth {
            reachable: true,
            protocol: "mock-sandbox-v2".into(),
            supports_chunked: true,
            supports_prune: true,
            max_raw_bytes: MAX_ARTIFACT_BYTES as u64,
        })
    }
}
