#!/usr/local/bin/python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Start private OpenSSH, restoring durable workspace identities after restart."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess


EXPECTED_MOUNT = "/opt/petunia/rootfs/workspaces"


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
