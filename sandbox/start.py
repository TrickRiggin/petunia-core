#!/usr/local/bin/python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Start private OpenSSH, restoring durable workspace identities after restart,
probing kernel Landlock/seccomp availability, and enforcing configured egress controls."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


EXPECTED_MOUNT = "/opt/petunia/rootfs/workspaces"
PR_GET_SECCOMP = 21
SYS_LANDLOCK_CREATE_RULESET_X86_64 = 444
SYS_LANDLOCK_CREATE_RULESET_AARCH64 = 444
LANDLOCK_CREATE_RULESET_VERSION = 1


def probe_kernel_isolation() -> dict:
    """Probes Linux seccomp and Landlock ABI availability on the host kernel."""
    seccomp_supported = False
    landlock_abi = 0
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = libc.prctl(PR_GET_SECCOMP, 0, 0, 0, 0)
        seccomp_supported = rc >= 0
    except OSError:
        seccomp_supported = False

    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        abi = libc.syscall(
            SYS_LANDLOCK_CREATE_RULESET_X86_64,
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
        )
        if abi > 0:
            landlock_abi = int(abi)
    except OSError:
        landlock_abi = 0

    status = {
        "event": "sandbox_kernel_isolation_probe",
        "seccomp_supported": seccomp_supported,
        "landlock_abi": landlock_abi,
    }
    sys.stderr.write(json.dumps(status) + "\n")
    sys.stderr.flush()

    if os.environ.get("PETUNIA_SANDBOX_REQUIRE_KERNEL_ISOLATION", "").strip() == "1":
        if not seccomp_supported or landlock_abi <= 0:
            raise RuntimeError(
                f"Required kernel isolation unavailable (seccomp={seccomp_supported}, landlock_abi={landlock_abi})."
            )
    return status


def configure_egress_policy() -> dict:
    """Enforces explicit egress policy for ALL employee UIDs (`>= 20000`, matching
    `control.py`'s `20000 + ... % 1000000000` UID allocation!).

    Supported `PETUNIA_SANDBOX_EGRESS_MODE` values:
    - `none` (default): blocks outbound non-loopback traffic from employee UIDs when `iptables`
      and `CAP_NET_ADMIN` are available; fails closed by default in production (unless
      `PETUNIA_SANDBOX_ALLOW_EPHEMERAL=1` and `PETUNIA_SANDBOX_REQUIRE_EGRESS_ENFORCEMENT` is not `"1"`).
    - `allowlist`: allows only comma-separated CIDRs/IPs in `PETUNIA_SANDBOX_EGRESS_ALLOWLIST`
      for employee UIDs and drops all other outbound traffic.
    - `unrestricted`: explicitly opts out of firewall rules (for isolated test networks).
    """
    mode = os.environ.get("PETUNIA_SANDBOX_EGRESS_MODE", "none").strip().lower()
    allow_ephemeral = os.environ.get("PETUNIA_SANDBOX_ALLOW_EPHEMERAL", "").strip() == "1"
    req_env = os.environ.get("PETUNIA_SANDBOX_REQUIRE_EGRESS_ENFORCEMENT", "").strip()
    if req_env == "1":
        require = True
    elif req_env == "0":
        require = False
    else:
        # Fail closed in non-ephemeral production deployments whenever mode is `none` or `allowlist`!
        require = (not allow_ephemeral) and (mode in {"none", "allowlist"})

    uid_range = "20000-2147483647"
    enforced = False
    reason = "not_attempted"

    if mode == "unrestricted":
        reason = "unrestricted_mode"
    elif mode in {"none", "allowlist"}:
        iptables = shutil.which("iptables")
        if not iptables:
            reason = "iptables_missing"
        else:
            try:
                # Apply rules strictly across the full employee UID range (20000..2147483647),
                # leaving root/sshd control traffic unaffected.
                subprocess.run(
                    [iptables, "-w", "-C", "OUTPUT", "-m", "owner", "--uid-owner", uid_range, "-o", "lo", "-j", "ACCEPT"],
                    check=False, capture_output=True,
                )
                cmds = [
                    [iptables, "-w", "-A", "OUTPUT", "-m", "owner", "--uid-owner", uid_range, "-o", "lo", "-j", "ACCEPT"],
                    [iptables, "-w", "-A", "OUTPUT", "-m", "owner", "--uid-owner", uid_range, "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"],
                ]
                if mode == "allowlist":
                    raw_allow = os.environ.get("PETUNIA_SANDBOX_EGRESS_ALLOWLIST", "")
                    for cidr in [c.strip() for c in raw_allow.split(",") if c.strip()]:
                        cmds.append(
                            [iptables, "-w", "-A", "OUTPUT", "-m", "owner", "--uid-owner", uid_range, "-d", cidr, "-j", "ACCEPT"]
                        )
                cmds.append(
                    [iptables, "-w", "-A", "OUTPUT", "-m", "owner", "--uid-owner", uid_range, "-j", "REJECT"]
                )
                for cmd in cmds:
                    subprocess.run(cmd, check=True, capture_output=True)
                enforced = True
                reason = "iptables_enforced"
            except subprocess.SubprocessError:
                enforced = False
                reason = "cap_net_admin_unavailable_rely_on_network_namespace"

        if require and not enforced:
            raise RuntimeError(
                f"Egress enforcement required for mode '{mode}', but firewall rules could not be applied ({reason}). "
                "Grant CAP_NET_ADMIN or set PETUNIA_SANDBOX_REQUIRE_EGRESS_ENFORCEMENT=0 when using external network-namespace isolation."
            )
    else:
        raise RuntimeError(f"Unsupported PETUNIA_SANDBOX_EGRESS_MODE: {mode}")

    info = {
        "event": "sandbox_egress_policy",
        "mode": mode,
        "uid_range": uid_range,
        "enforced_in_container": enforced,
        "detail": reason,
    }
    sys.stderr.write(json.dumps(info) + "\n")
    sys.stderr.flush()
    return info


def main() -> None:
    vol_path = os.environ.get("PETUNIA_SANDBOX_VOLUME_PATH") or os.environ.get(
        "RAILWAY_VOLUME_MOUNT_PATH"
    )
    allow_ephemeral = os.environ.get("PETUNIA_SANDBOX_ALLOW_EPHEMERAL", "").strip() == "1"
    if not allow_ephemeral and vol_path != EXPECTED_MOUNT:
        raise RuntimeError(
            f"A durable volume must be mounted at {EXPECTED_MOUNT} "
            "(set PETUNIA_SANDBOX_VOLUME_PATH or PETUNIA_SANDBOX_ALLOW_EPHEMERAL=1 for tests)."
        )

    probe_kernel_isolation()
    configure_egress_policy()

    os.umask(0o077)
    root = Path(EXPECTED_MOUNT)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("Sandbox volume must be an ordinary directory.")
    root.chmod(0o755)
    for name in ("resolv.conf", "hosts"):
        shutil.copyfile(f"/etc/{name}", f"/opt/petunia/rootfs/etc/{name}")

    from importlib.machinery import SourceFileLoader

    module_spec = importlib.util.spec_from_loader(
        "sandbox_control",
        SourceFileLoader("sandbox_control", "/usr/local/bin/petunia-sandbox-control"),
    )
    assert module_spec is not None and module_spec.loader is not None
    control = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(control)

    public_key = control.validate_public_key(os.environ.get("PETUNIA_SANDBOX_CONTROL_PUBLIC_KEY"))
    keys = Path("/etc/ssh/authorized_keys")
    keys.mkdir(mode=0o755, exist_ok=True)
    keys.chmod(0o755)
    (keys / "petunia-control").write_text(f"restrict {public_key}\n", encoding="utf-8")
    (keys / "petunia-control").chmod(0o644)

    identities = root / ".identities"
    if identities.exists():
        control.ordinary_directory(identities)
        for path in identities.glob("employee-*.json"):
            if path.is_symlink():
                raise RuntimeError("Refusing symlinked sandbox identity.")
            identity = json.loads(path.read_text(encoding="utf-8"))
            control.provision(control.profile_name(identity["profile"]), identity["public_key"])

    host = root / ".host"
    host.mkdir(mode=0o700, exist_ok=True)
    control.ordinary_directory(host)
    host.chmod(0o700)
    host_key = host / "ssh_host_ed25519_key"
    if host_key.is_symlink():
        raise RuntimeError("Refusing symlinked SSH host key.")
    if not host_key.exists():
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)], check=True
        )

    Path("/run/sshd").mkdir(mode=0o755, exist_ok=True)
    subprocess.run(["/usr/sbin/sshd", "-t"], check=True)
    # Do not propagate deployment environment to employee login processes.
    os.execve("/usr/sbin/sshd", ["/usr/sbin/sshd", "-D", "-e"], {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"})


if __name__ == "__main__":
    main()
