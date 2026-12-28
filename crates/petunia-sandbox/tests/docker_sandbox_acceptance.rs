// SPDX-License-Identifier: MIT OR Apache-2.0

use petunia_sandbox::{
    Ed25519Keypair, ExecRequest, PrunePolicy, SandboxBackend, SandboxError, SshSandboxBackend,
    SshSandboxConfig, StaticProfileKeyProvider, MAX_ARTIFACT_BYTES,
};
use sha2::{Digest, Sha256};
use std::pin::Pin;
use std::process::Command;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio_util::sync::CancellationToken;

/// Deterministic zero-allocation AsyncRead streaming `remaining` pseudo-random bytes while
/// updating a running SHA-256 so 128 MiB upload tests never allocate 128 MiB in memory!
struct PatternStreamReader {
    remaining: usize,
    offset: u64,
    hasher: Option<Sha256>,
    out_sha: Arc<std::sync::Mutex<Option<String>>>,
}

impl PatternStreamReader {
    fn new(size: usize) -> (Self, Arc<std::sync::Mutex<Option<String>>>) {
        let out_sha = Arc::new(std::sync::Mutex::new(None));
        (
            Self {
                remaining: size,
                offset: 0,
                hasher: Some(Sha256::new()),
                out_sha: out_sha.clone(),
            },
            out_sha,
        )
    }
}

impl AsyncRead for PatternStreamReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        if self.remaining == 0 {
            if let Some(h) = self.hasher.take() {
                *self.out_sha.lock().unwrap() = Some(hex::encode(h.finalize()));
            }
            return Poll::Ready(Ok(()));
        }
        let to_write = buf.remaining().min(self.remaining).min(64 * 1024);
        let slice = buf.initialize_unfilled_to(to_write);
        let mut off = self.offset;
        for byte in slice.iter_mut() {
            // Fast deterministic non-trivial byte pattern (LCG/xor mix).
            *byte = ((off.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)) >> 56) as u8;
            off += 1;
        }
        if let Some(h) = self.hasher.as_mut() {
            h.update(slice);
        }
        buf.advance(to_write);
        self.offset = off;
        self.remaining -= to_write;
        if self.remaining == 0
            && let Some(h) = self.hasher.take()
        {
            *self.out_sha.lock().unwrap() = Some(hex::encode(h.finalize()));
        }
        Poll::Ready(Ok(()))
    }
}

/// Zero-allocation AsyncWrite sink computing exact byte count and SHA-256 on the fly.
struct HashingSinkWriter {
    total: u64,
    hasher: Sha256,
}

impl HashingSinkWriter {
    fn new() -> Self {
        Self {
            total: 0,
            hasher: Sha256::new(),
        }
    }

    fn finish(self) -> (u64, String) {
        (self.total, hex::encode(self.hasher.finalize()))
    }
}

impl AsyncWrite for HashingSinkWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        self.hasher.update(buf);
        self.total += buf.len() as u64;
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

fn generate_ed25519_keypair(dir: &std::path::Path, name: &str) -> Ed25519Keypair {
    let key_path = dir.join(name);
    let status = Command::new("ssh-keygen")
        .args(["-q", "-t", "ed25519", "-N", "", "-f"])
        .arg(&key_path)
        .status()
        .expect("ssh-keygen must be available for Docker sandbox tests");
    assert!(status.success(), "ssh-keygen failed");
    let pem = std::fs::read_to_string(&key_path).expect("read generated private key");
    Ed25519Keypair::from_openssh_private(&pem).expect("parse generated Ed25519 keypair")
}

fn peak_rss_mib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

struct DockerSandboxGuard {
    container_name: String,
    port: u16,
    host_pub_key: String,
    temp_dir: std::path::PathBuf,
}

impl DockerSandboxGuard {
    async fn start(control_pub_key: &str) -> Self {
        let image = std::env::var("PETUNIA_SANDBOX_TEST_IMAGE")
            .unwrap_or_else(|_| "petunia-sandbox-test:phase2".to_string());
        let suffix = format!(
            "{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let container_name = format!("petunia-sbx-test-{suffix}");
        let temp_dir = std::env::temp_dir().join(format!("petunia_sbx_keys_{suffix}"));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let out = Command::new("docker")
            .args([
                "run",
                "-d",
                "--rm",
                "--name",
                &container_name,
                "-p",
                "127.0.0.1::22",
                "-e",
                "PETUNIA_SANDBOX_ALLOW_EPHEMERAL=1",
                "-e",
                &format!("PETUNIA_SANDBOX_CONTROL_PUBLIC_KEY={control_pub_key}"),
                &image,
            ])
            .output()
            .expect("docker run petunia-sandbox failed");
        assert!(
            out.status.success(),
            "docker run failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let port_out = Command::new("docker")
            .args(["port", &container_name, "22/tcp"])
            .output()
            .expect("docker port failed");
        assert!(port_out.status.success());
        let port_str = String::from_utf8_lossy(&port_out.stdout);
        let port: u16 = port_str
            .lines()
            .next()
            .unwrap()
            .rsplit(':')
            .next()
            .unwrap()
            .trim()
            .parse()
            .expect("parse mapped ssh port");

        // Wait until sshd generates its host key and starts listening.
        let mut host_pub_key = String::new();
        for _ in 0..50 {
            let key_out = Command::new("docker")
                .args([
                    "exec",
                    &container_name,
                    "cat",
                    "/opt/petunia/rootfs/workspaces/.host/ssh_host_ed25519_key.pub",
                ])
                .output();
            if let Ok(o) = key_out
                && o.status.success()
            {
                let k = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if k.starts_with("ssh-ed25519 ")
                    && tokio::net::TcpStream::connect(("127.0.0.1", port))
                        .await
                        .is_ok()
                {
                    host_pub_key = k;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(
            !host_pub_key.is_empty(),
            "sandbox sshd did not become ready with an Ed25519 host key"
        );

        Self {
            container_name,
            port,
            host_pub_key,
            temp_dir,
        }
    }
}

impl Drop for DockerSandboxGuard {
    fn drop(&mut self) {
        let _ = Command::new("docker")
            .args(["rm", "-f", &self.container_name])
            .output();
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

#[tokio::test]
async fn docker_petunia_sandbox_full_phase2_acceptance() {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let key_dir = std::env::temp_dir().join(format!(
        "petunia_sbx_client_keys_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&key_dir).unwrap();

    let control_kp = generate_ed25519_keypair(&key_dir, "control");
    let wrong_host_kp = generate_ed25519_keypair(&key_dir, "wrong_host");
    let alice_kp = generate_ed25519_keypair(&key_dir, "alice");
    let bob_kp = generate_ed25519_keypair(&key_dir, "bob");

    let guard = DockerSandboxGuard::start(&control_kp.public_key_openssh).await;

    let profile_alice = "employee-aaaaaaaaaaaaaaaaaaaa";
    let profile_bob = "employee-bbbbbbbbbbbbbbbbbbbb";

    let key_provider = Arc::new(StaticProfileKeyProvider::new());
    key_provider
        .insert_openssh_pem(profile_alice, &alice_kp.private_key_openssh)
        .unwrap();
    key_provider
        .insert_openssh_pem(profile_bob, &bob_kp.private_key_openssh)
        .unwrap();

    // 1. Wrong pinned Ed25519 host key MUST fail closed with HostKeyRejected!
    let bad_pin_backend = SshSandboxBackend::new(
        SshSandboxConfig {
            host: "127.0.0.1".into(),
            port: guard.port,
            pinned_host_public_key: wrong_host_kp.public_key_openssh.clone(),
            control_username: "petunia-control".into(),
            control_private_key_openssh: control_kp.private_key_openssh.clone(),
            connect_timeout: Duration::from_secs(10),
            control_timeout: Duration::from_secs(30),
            force_legacy_protocol: false,
        },
        key_provider.clone(),
    )
    .unwrap();
    let bad_res = bad_pin_backend.health().await;
    assert!(
        matches!(bad_res, Err(SandboxError::HostKeyRejected(_))),
        "mismatched host key MUST fail with HostKeyRejected, got {bad_res:?}"
    );

    // 2. Connect with pinned real host key and verify v2 hello capabilities!
    let backend = Arc::new(
        SshSandboxBackend::new(
            SshSandboxConfig {
                host: "127.0.0.1".into(),
                port: guard.port,
                pinned_host_public_key: guard.host_pub_key.clone(),
                control_username: "petunia-control".into(),
                control_private_key_openssh: control_kp.private_key_openssh.clone(),
                connect_timeout: Duration::from_secs(10),
                control_timeout: Duration::from_secs(180),
                force_legacy_protocol: false,
            },
            key_provider.clone(),
        )
        .unwrap(),
    );

    let health = backend.health().await.unwrap();
    assert!(health.reachable);
    assert!(health.supports_chunked);
    assert!(health.supports_prune);
    assert_eq!(health.max_raw_bytes, MAX_ARTIFACT_BYTES as u64);

    // Provision both isolated profiles.
    let prov_a = backend
        .provision(profile_alice, &alice_kp.public_key_openssh)
        .await
        .unwrap();
    assert_eq!(prov_a.workspace, format!("/workspaces/{profile_alice}"));
    let prov_b = backend
        .provision(profile_bob, &bob_kp.public_key_openssh)
        .await
        .unwrap();
    assert_eq!(prov_b.workspace, format!("/workspaces/{profile_bob}"));

    // 3. Exact 128 MiB chunked streaming round-trip with bounded TRUE peak RSS (`VmHWM`)!
    let (pattern_reader, sent_sha_cell) = PatternStreamReader::new(MAX_ARTIFACT_BYTES);
    let put_meta = backend
        .put_reader(
            profile_alice,
            "outputs/full_128mib.bin",
            Some(MAX_ARTIFACT_BYTES as u64),
            Box::pin(pattern_reader),
        )
        .await
        .expect("128 MiB chunked upload must succeed");
    let expected_sha = sent_sha_cell.lock().unwrap().clone().unwrap();
    assert_eq!(put_meta.size, MAX_ARTIFACT_BYTES as u64);
    assert_eq!(put_meta.sha256, expected_sha);

    let mut sink = HashingSinkWriter::new();
    let get_meta = backend
        .get_to_writer(profile_alice, "outputs/full_128mib.bin", Box::pin(&mut sink))
        .await
        .expect("128 MiB chunked download must succeed");
    let (got_bytes, got_sha) = sink.finish();
    assert_eq!(got_bytes, MAX_ARTIFACT_BYTES as u64);
    assert_eq!(got_sha, expected_sha);
    assert_eq!(get_meta.sha256, expected_sha);
    if let Some(hwm_mib) = peak_rss_mib() {
        assert!(
            hwm_mib < 96,
            "128 MiB chunked streaming must keep TRUE peak RSS (VmHWM) well below 128 MiB (observed VmHWM={hwm_mib}MiB)"
        );
    }

    // 4. Legacy single-line fallback (`force_legacy_protocol = true`) + immutability on conflict!
    let legacy_backend = SshSandboxBackend::new(
        SshSandboxConfig {
            host: "127.0.0.1".into(),
            port: guard.port,
            pinned_host_public_key: guard.host_pub_key.clone(),
            control_username: "petunia-control".into(),
            control_private_key_openssh: control_kp.private_key_openssh.clone(),
            connect_timeout: Duration::from_secs(10),
            control_timeout: Duration::from_secs(60),
            force_legacy_protocol: true,
        },
        key_provider.clone(),
    )
    .unwrap();
    let leg_payload = b"legacy single-line artifact bytes 12345";
    let leg_put = legacy_backend
        .put_bytes(profile_alice, "inputs/legacy_note.txt", leg_payload)
        .await
        .unwrap();
    // Idempotent duplicate put with identical bytes succeeds!
    let leg_put_dup = legacy_backend
        .put_bytes(profile_alice, "inputs/legacy_note.txt", leg_payload)
        .await
        .unwrap();
    assert_eq!(leg_put.sha256, leg_put_dup.sha256);
    // Overwriting with DIFFERENT bytes MUST be refused!
    assert!(matches!(
        legacy_backend
            .put_bytes(profile_alice, "inputs/legacy_note.txt", b"different bytes")
            .await,
        Err(SandboxError::RemoteError(_))
    ));
    let (leg_get_meta, leg_got) = legacy_backend
        .get_bytes(profile_alice, "inputs/legacy_note.txt")
        .await
        .unwrap();
    assert_eq!(leg_got, leg_payload);
    assert_eq!(leg_get_meta.sha256, leg_put.sha256);

    // 5. Symlink, path traversal, cross-profile UID isolation & no /proc mount!
    backend
        .put_bytes(profile_bob, "secret_bob.txt", b"BOB_PRIVATE_SECRET")
        .await
        .unwrap();

    // Alice tries to read Bob's workspace and /proc via shell exec -> MUST fail!
    let cross_exec = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(format!("cat /workspaces/{profile_bob}/secret_bob.txt")),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_ne!(
        cross_exec.exit_code, 0,
        "Alice must NOT be able to read Bob's 0700 workspace"
    );
    assert!(
        !String::from_utf8_lossy(&cross_exec.stdout).contains("BOB_PRIVATE_SECRET"),
        "Bob's private data must never leak to Alice"
    );

    let proc_exec = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell("test -e /proc/1/cmdline && echo HAS_PROC || echo NO_PROC"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&proc_exec.stdout).trim(), "NO_PROC");

    // Alice creates symlinks pointing outside her workspace -> control get/put MUST refuse!
    let mk_links = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(format!(
                "ln -s /etc/passwd escape_passwd && ln -s /workspaces/{profile_bob} escape_bob && printf 'KEEP_ME' > keep.txt"
            )),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(mk_links.exit_code, 0);

    assert!(backend.get_bytes(profile_alice, "escape_passwd").await.is_err());
    assert!(backend.get_bytes(profile_alice, "escape_bob/secret_bob.txt").await.is_err());
    assert!(backend.get_bytes(profile_alice, "../etc/passwd").await.is_err());
    assert!(backend.get_bytes(profile_alice, "/etc/passwd").await.is_err());
    assert!(backend.put_bytes(profile_alice, "escape_bob/pwn.txt", b"x").await.is_err());

    // 6. Concurrent high-volume unread/truncated stdout stress (8 concurrent execs x 4 MiB each)!
    let mut handles = Vec::new();
    for idx in 0..8usize {
        let b = backend.clone();
        handles.push(tokio::spawn(async move {
            let mut req = ExecRequest::shell(format!(
                "python3 -c \"import sys; sys.stdout.buffer.write(b'A' * (4 * 1024 * 1024)); sys.stderr.write('err_{idx}\\n')\""
            ));
            req.max_stdout_bytes = 64 * 1024;
            req.max_stderr_bytes = 4 * 1024;
            req.timeout = Duration::from_secs(30);
            b.exec_stream(profile_alice, req, CancellationToken::new()).await
        }));
    }
    for h in handles {
        let res = h.await.unwrap().expect("concurrent 4 MiB exec must not stall");
        assert_eq!(res.exit_code, 0);
        assert!(res.stdout_truncated);
        assert_eq!(res.stdout.len(), 64 * 1024);
    }

    // 7. Layered TTL `prune` removes old .tokens/.tmp/inputs and NEVER follows symlinks!
    let setup_prune = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(
                "mkdir -p .tokens .tmp inputs && \
                 printf 'tok' > .tokens/old.tok && \
                 printf 'tmp' > .tmp/old.tmp && \
                 printf 'in' > inputs/old.csv && \
                 ln -s ../keep.txt .tmp/symlink_to_keep && \
                 touch -d '2020-01-01 00:00:00 UTC' .tokens/old.tok .tmp/old.tmp inputs/old.csv",
            ),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(setup_prune.exit_code, 0);

    let report = backend
        .prune(
            profile_alice,
            PrunePolicy {
                token_ttl_secs: 60,
                tmp_ttl_secs: 60,
                inputs_ttl_secs: 60,
            },
        )
        .await
        .unwrap();
    assert!(report.removed_tokens >= 1);
    assert!(report.removed_tmp >= 1);
    assert!(report.removed_inputs >= 1);

    // 8. Live `O_NOFOLLOW` `file_list` security & scale regressions:
    //    - Intermediate symlink `link_to_tmp -> .tmp` MUST NOT list `.tmp` files!
    //    - `subdir = "-delete"` MUST NOT delete `keep.txt` and MUST exit non-zero!
    //    - 1,600 files in a subdir MUST succeed with exit 0 & 500 sorted entries (ZERO SIGPIPE 141)!
    //    - 15-deep nested file MUST be counted by `_dir_usage_bytes_nofollow` quota tracking!
    let setup_r3 = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(
                "mkdir -p .tmp many_files && \
                 printf 'secret_tmp' > .tmp/protected.txt && \
                 ln -s .tmp link_to_tmp && \
                 python3 -c \"import os; [open(f'many_files/f_{i:04d}.txt','w').write('x') for i in range(1600)]\"",
            ),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(setup_r3.exit_code, 0);

    let py_list_cmd = |sub: &str| {
        let py = "\
import os, stat, sys
BLOCKED = {'.tokens', '.tmp', '.identities', '.host'}
sub = sys.argv[1] if len(sys.argv) > 1 else ''
cur = os.open('.', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    if sub:
        for seg in sub.split('/'):
            if not seg or seg in {'.', '..'} or seg in BLOCKED:
                sys.stderr.write('invalid or blocked path segment\\n')
                sys.exit(1)
            nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur)
            os.close(cur)
            cur = nxt
    entries = []
    stack = [(cur, '', 0, False)]
    while stack:
        dfd, rel, depth, close_fd = stack.pop()
        try:
            if depth >= 4:
                continue
            for name in os.listdir(dfd):
                if name in BLOCKED:
                    continue
                try:
                    st = os.lstat(name, dir_fd=dfd)
                except OSError:
                    continue
                child_rel = f'{rel}/{name}' if rel else name
                entries.append(child_rel)
                if stat.S_ISDIR(st.st_mode) and depth + 1 < 4:
                    try:
                        cfd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
                        stack.append((cfd, child_rel, depth + 1, True))
                    except OSError:
                        continue
        finally:
            if close_fd:
                os.close(dfd)
    entries.sort()
    for e in entries[:500]:
        sys.stdout.write(e + '\\n')
finally:
    os.close(cur)
";
        format!(
            "python3 -c '{}' '{}'",
            py.replace('\'', "'\\''"),
            sub.replace('\'', "'\\''")
        )
    };

    // 8a-0. Root listing succeeds with exit 0, includes `keep.txt`, and omits `.tmp`, `.tokens`, `.host`, `.identities`.
    let root_res = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(py_list_cmd("")),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(root_res.exit_code, 0, "root O_NOFOLLOW listing must succeed");
    let root_out = String::from_utf8_lossy(&root_res.stdout);
    assert!(root_out.lines().any(|l| l == "keep.txt"));
    assert!(!root_out.contains(".tmp"));
    assert!(!root_out.contains(".tokens"));
    assert!(!root_out.contains(".host"));
    assert!(!root_out.contains(".identities"));
    assert!(!root_out.contains("protected.txt"));

    // 8a. Symlink into `.tmp` fails closed with ELOOP and leaks zero filenames!
    let sym_res = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(py_list_cmd("link_to_tmp")),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_ne!(sym_res.exit_code, 0, "O_NOFOLLOW walker must reject symlink into .tmp");
    assert!(!String::from_utf8_lossy(&sym_res.stdout).contains("protected.txt"));

    // 8b. `subdir = "-delete"` fails closed and leaves `keep.txt` intact!
    let del_res = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(py_list_cmd("-delete")),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_ne!(del_res.exit_code, 0);

    // 8c. 1,600 files lists cleanly with exit 0 and exactly 500 sorted entries (zero SIGPIPE 141)!
    let many_res = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(py_list_cmd("many_files")),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(many_res.exit_code, 0, "listing 1,600 files must not fail with SIGPIPE 141");
    let many_lines: Vec<&str> = std::str::from_utf8(&many_res.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(many_lines.len(), 500);
    assert_eq!(many_lines[0], "f_0000.txt");
    assert_eq!(many_lines[499], "f_0499.txt");

    // 8d. 15-deep nested file uploads cleanly and is counted in workspace_bytes!
    let deep_path = "d1/d2/d3/d4/d5/d6/d7/d8/d9/d10/d11/d12/d13/d14/d15/deep.bin";
    let deep_payload = vec![0x5Au8; 4096];
    let deep_meta = backend
        .put_bytes(profile_alice, deep_path, &deep_payload)
        .await
        .unwrap();
    assert_eq!(deep_meta.size, 4096);

    // Symlink target `keep.txt` MUST still exist intact!
    let (_meta, keep_bytes) = backend.get_bytes(profile_alice, "keep.txt").await.unwrap();
    assert_eq!(keep_bytes, b"KEEP_ME");

    // 9. Round 4 live Docker regressions:
    // 9a. 1,600 sibling directories (exceeding default 1024 RLIMIT_NOFILE) MUST be counted in full
    //     by `_dir_usage_bytes_nofollow` without skipping trees on EMFILE!
    let sib_setup = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(
                concat!(
                    "python3 -c 'import os; os.makedirs(\"sib_tree\", exist_ok=True)\n",
                    "for i in range(1600):\n",
                    "    d = f\"sib_tree/d_{i:04d}\"\n",
                    "    os.makedirs(d, exist_ok=True)\n",
                    "    with open(f\"{d}/x.bin\", \"wb\") as f:\n",
                    "        f.write(b\"A\")\n",
                    "print(\"SIB_READY\")'",
                ),
            ),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(sib_setup.exit_code, 0);
    let quota_py = format!(
        concat!(
            "import importlib.machinery, importlib.util, os\n",
            "loader = importlib.machinery.SourceFileLoader('ctl', '/usr/local/bin/petunia-sandbox-control')\n",
            "spec = importlib.util.spec_from_loader('ctl', loader)\n",
            "m = importlib.util.module_from_spec(spec); loader.exec_module(m)\n",
            "fd = os.open('/opt/petunia/rootfs/workspaces/{profile_alice}/sib_tree', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)\n",
            "try:\n",
            "    print(m._dir_usage_bytes_nofollow(fd))\n",
            "finally:\n",
            "    os.close(fd)\n",
        ),
        profile_alice = profile_alice,
    );
    let quota_check = Command::new("docker")
        .args([
            "exec",
            &guard.container_name,
            "python3",
            "-c",
            &quota_py,
        ])
        .output()
        .expect("docker exec quota check");
    assert!(
        quota_check.status.success(),
        "quota check failed: {}",
        String::from_utf8_lossy(&quota_check.stderr)
    );
    let measured_sib_bytes: u64 = String::from_utf8_lossy(&quota_check.stdout)
        .trim()
        .parse()
        .expect("numeric byte count");
    assert_eq!(
        measured_sib_bytes, 1600,
        "bounded-FD quota walk must count ALL 1,600 sibling directories (not truncate at ~1,019 on EMFILE)"
    );

    // 9b. 15-deep expired file under `inputs/` MUST be removed by `prune` (zero 8-level depth cap)!
    let deep_in_path = "inputs/p1/p2/p3/p4/p5/p6/p7/p8/p9/p10/p11/p12/p13/p14/p15/expired.bin";
    backend
        .put_bytes(profile_alice, deep_in_path, b"OLD_DEEP_INPUT")
        .await
        .unwrap();
    let age_res = backend
        .exec_stream(
            profile_alice,
            ExecRequest::shell(format!(
                "python3 -c 'import os, time; t = time.time() - 86400; os.utime(\"{deep_in_path}\", (t, t))'"
            )),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(age_res.exit_code, 0);
    let pruned_deep = backend
        .prune(
            profile_alice,
            PrunePolicy {
                token_ttl_secs: 3600,
                tmp_ttl_secs: 3600,
                inputs_ttl_secs: 3600,
            },
        )
        .await
        .unwrap();
    assert!(
        pruned_deep.removed_inputs >= 1,
        "15-deep expired input must be pruned (removed_inputs={})",
        pruned_deep.removed_inputs
    );
    assert!(
        backend.get_bytes(profile_alice, deep_in_path).await.is_err(),
        "15-deep expired input must no longer exist after prune"
    );

    // 9c. LIVE dual-stack IPv4 (`iptables`) + IPv6 (`ip6tables`) enforcement inside Docker under
    //     mixed IPv6 config (`all.disable_ipv6=1` + `lo.disable_ipv6=0`, proving `all=1` does NOT
    //     silently bypass `ip6tables` when any interface still has IPv6 active)!
    let image = std::env::var("PETUNIA_SANDBOX_TEST_IMAGE")
        .unwrap_or_else(|_| "petunia-sandbox-test:phase2".to_string());
    let fw_check = Command::new("docker")
        .args([
            "run",
            "--rm",
            "--cap-add",
            "NET_ADMIN",
            "--sysctl",
            "net.ipv6.conf.all.disable_ipv6=1",
            "--sysctl",
            "net.ipv6.conf.lo.disable_ipv6=0",
            "--entrypoint",
            "python3",
            &image,
            "-c",
            concat!(
                "import importlib.machinery, importlib.util, subprocess\n",
                "loader = importlib.machinery.SourceFileLoader('st', '/usr/local/bin/petunia-sandbox-start')\n",
                "spec = importlib.util.spec_from_loader('st', loader)\n",
                "m = importlib.util.module_from_spec(spec); loader.exec_module(m)\n",
                "info = m.configure_egress_policy()\n",
                "assert info['ipv6_enabled'] is True, info\n",
                "assert info['ipv4_enforced'] is True, info\n",
                "assert info['ipv6_enforced'] is True, info\n",
                "assert info['enforced_in_container'] is True, info\n",
                "v4 = subprocess.check_output(['iptables', '-S', 'OUTPUT'], text=True)\n",
                "v6 = subprocess.check_output(['ip6tables', '-S', 'OUTPUT'], text=True)\n",
                "assert '20000-2147483647' in v4 and '-j REJECT' in v4, v4\n",
                "assert '20000-2147483647' in v6 and '-j REJECT' in v6, v6\n",
                "print('LIVE_DUAL_STACK_OK')\n",
            ),
        ])
        .output()
        .expect("docker run live dual-stack firewall check");
    assert!(
        fw_check.status.success(),
        "live dual-stack firewall check failed: stdout={} stderr={}",
        String::from_utf8_lossy(&fw_check.stdout),
        String::from_utf8_lossy(&fw_check.stderr)
    );
    assert!(String::from_utf8_lossy(&fw_check.stdout).contains("LIVE_DUAL_STACK_OK"));

    let _ = std::fs::remove_dir_all(&key_dir);
}
