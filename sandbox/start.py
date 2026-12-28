#!/usr/local/bin/python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Start private OpenSSH, restoring durable workspace identities after restart,
probing kernel Landlock/seccomp availability, and enforcing configured egress controls."""
import ctypes
import importlib.util
import ipaddress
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


def _kernel_ipv6_enabled() -> bool:
    """Returns True whenever IPv6 is compiled into / present in the container kernel
    (`/proc/sys/net/ipv6` or `/proc/net/if_inet6` exists).
    We ALWAYS enforce `ip6tables` whenever the kernel supports IPv6—even if `all.disable_ipv6=1`
    at startup—so mixed per-interface sysctls (`all=1` with `eth0=0`) or later IPv6 enablement
    can NEVER bypass IPv6 egress firewall rules!"""
    return Path("/proc/sys/net/ipv6").exists() or Path("/proc/net/if_inet6").exists()


def _ensure_firewall_rules(binary: str, uid_range: str, allow_cidrs: list[str]) -> None:
    rules = [
        ["-m", "owner", "--uid-owner", uid_range, "-o", "lo", "-j", "ACCEPT"],
        [
            "-m",
            "owner",
            "--uid-owner",
            uid_range,
            "-m",
            "conntrack",
            "--ctstate",
            "ESTABLISHED,RELATED",
            "-j",
            "ACCEPT",
        ],
    ]
    for cidr in allow_cidrs:
        rules.append(
            ["-m", "owner", "--uid-owner", uid_range, "-d", cidr, "-j", "ACCEPT"]
        )
    rules.append(["-m", "owner", "--uid-owner", uid_range, "-j", "REJECT"])
    for rule in rules:
        check = subprocess.run(
            [binary, "-w", "-C", "OUTPUT", *rule],
            check=False,
            capture_output=True,
        )
        if check.returncode != 0:
            subprocess.run(
                [binary, "-w", "-A", "OUTPUT", *rule],
                check=True,
                capture_output=True,
            )


def configure_egress_policy() -> dict:
    """Enforce configured employee-UID egress firewall rules across BOTH IPv4 (`iptables`) and
    IPv6 (`ip6tables`, whenever IPv6 is enabled in the kernel), or fail closed when required.

    Supported `PETUNIA_SANDBOX_EGRESS_MODE` values:
    - `none` (default): blocks outbound non-loopback IPv4 & IPv6 traffic from employee UIDs when
      `iptables`/`ip6tables` and `CAP_NET_ADMIN` are available; fails closed by default in
      production (unless `PETUNIA_SANDBOX_ALLOW_EPHEMERAL=1` and
      `PETUNIA_SANDBOX_REQUIRE_EGRESS_ENFORCEMENT` is not `"1"`).
    - `allowlist`: allows only comma-separated IPv4/IPv6 CIDRs/IPs in
      `PETUNIA_SANDBOX_EGRESS_ALLOWLIST` for employee UIDs and rejects all other outbound traffic.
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
    ipv6_enabled = _kernel_ipv6_enabled()
    ipv4_enforced = False
    ipv6_enforced = False
    enforced = False
    reason = "not_attempted"

    if mode == "unrestricted":
        reason = "unrestricted_mode"
    elif mode in {"none", "allowlist"}:
        v4_cidrs: list[str] = []
        v6_cidrs: list[str] = []
        if mode == "allowlist":
            raw_allow = os.environ.get("PETUNIA_SANDBOX_EGRESS_ALLOWLIST", "")
            for entry in [c.strip() for c in raw_allow.split(",") if c.strip()]:
                net = ipaddress.ip_network(entry, strict=False)
                if net.version == 4:
                    v4_cidrs.append(str(net))
                else:
                    v6_cidrs.append(str(net))

        iptables = shutil.which("iptables")
        ip6tables = shutil.which("ip6tables")
        if not iptables:
            reason = "iptables_missing"
        elif ipv6_enabled and not ip6tables:
            reason = "ip6tables_missing"
        else:
            try:
                _ensure_firewall_rules(iptables, uid_range, v4_cidrs)
                ipv4_enforced = True
                if ipv6_enabled:
                    assert ip6tables is not None
                    _ensure_firewall_rules(ip6tables, uid_range, v6_cidrs)
                    ipv6_enforced = True
                    enforced = True
                    reason = "iptables_and_ip6tables_enforced"
                else:
                    enforced = True
                    reason = "iptables_enforced_ipv6_disabled"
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
        "ipv6_enabled": ipv6_enabled,
        "ipv4_enforced": ipv4_enforced,
        "ipv6_enforced": ipv6_enforced,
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
