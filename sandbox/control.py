#!/usr/local/bin/python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Restricted SSH control protocol for Petunia isolated workspaces.

Only the forced-command control account can invoke this program as root.
Employee SSH sessions enter their own OpenSSH chroot with separate Unix UIDs;
no provider credentials live inside the sandbox image.

Wire protocol (NDJSON over stdin/stdout):
- Legacy compatible single-line actions: `provision`, `put`, `get`.
- Upgraded actions:
  - `hello` (or `op: "hello"`): advertises chunked streaming + prune capabilities.
  - `put_begin` -> N x `put_chunk` -> `put_end`: 1 MiB streaming upload with
    streaming SHA-256 verification and atomic O_NOFOLLOW | O_EXCL publication.
  - `get_begin`: streams `meta`, N x `chunk`, `end` (1 MiB chunks) without
    buffering up to 128 MiB in memory.
  - `prune`: drops to employee UID and removes expired files under `.tokens`,
    `.tmp`, and `inputs` strictly with O_NOFOLLOW.
"""
from __future__ import annotations

import base64
import binascii
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pwd
import re
import secrets
import stat
import subprocess
import sys
import time


ROOT = Path("/opt/petunia/rootfs/workspaces")
TEMPLATE = Path("/opt/petunia/rootfs")
KEYS = Path("/etc/ssh/authorized_keys")
MAX_BYTES = 128 * 1024 * 1024
PROFILE_QUOTA_BYTES = int(os.environ.get("PETUNIA_SANDBOX_PROFILE_QUOTA_BYTES", str(512 * 1024 * 1024)))
CHUNK_BYTES = 1024 * 1024
MAX_CHUNK_LINE_BYTES = 2 * 1024 * 1024
PROFILE_RE = re.compile(r"employee-[0-9a-f]{20}\Z")


def _dir_usage_bytes_nofollow(root_fd: int) -> int:
    """Bounded-FD iterative O_NOFOLLOW disk-usage walk with zero shallow depth cutoff.
    Holds strictly O(depth) open directory FDs simultaneously (never O(breadth) across siblings),
    so thousands of sibling directories never exhaust RLIMIT_NOFILE. Propagates EMFILE/ENFILE
    fail-closed rather than silently skipping trees."""
    total = 0
    stack: list[tuple[int, object, bool]] = [(root_fd, iter(os.listdir(root_fd)), False)]
    try:
        while stack:
            dir_fd, name_iter, should_close = stack[-1]
            try:
                name = next(name_iter)
            except StopIteration:
                stack.pop()
                if should_close:
                    os.close(dir_fd)
                continue
            if name in {".", ".."}:
                continue
            try:
                st = os.lstat(name, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno in (errno.EMFILE, errno.ENFILE):
                    raise
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
            elif stat.S_ISDIR(st.st_mode):
                try:
                    child_fd = os.open(
                        name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd
                    )
                except OSError as exc:
                    if exc.errno in (errno.EMFILE, errno.ENFILE):
                        raise
                    continue
                try:
                    child_names = os.listdir(child_fd)
                except OSError as exc:
                    os.close(child_fd)
                    if exc.errno in (errno.EMFILE, errno.ENFILE):
                        raise
                    continue
                stack.append((child_fd, iter(child_names), True))
    finally:
        for fd, _, should_close in stack:
            if should_close:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return total


def _acquire_profile_quota_lock(profile: str):
    """Acquires an exclusive per-profile lock file under `.identities/` (owned by root, unreachable
    from employee chroots) so concurrent uploads cannot race past `PROFILE_QUOTA_BYTES`."""
    identities = ROOT / ".identities"
    identities.mkdir(mode=0o700, exist_ok=True)
    lock_path = identities / f".quota-{profile}.lock"
    lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    return lock_fd


def profile_name(value: object) -> str:
    if not isinstance(value, str) or not PROFILE_RE.fullmatch(value):
        raise ValueError("Invalid sandbox profile.")
    return value


def ordinary_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Expected an ordinary directory.")


def validate_relative_path(relative: object) -> tuple[PurePosixPath, tuple[str, ...]]:
    if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
        raise ValueError("A relative workspace path is required.")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(p in {"..", "."} for p in relative.split("/")) or len(relative) > 1024:
        raise ValueError("Path must remain inside the employee workspace.")
    parts = path.parts
    if not parts or any(not part for part in relative.split("/")):
        raise ValueError("Invalid workspace path.")
    return path, parts


def account(profile: str, uid: int) -> None:
    home = f"/workspaces/{profile}"
    try:
        entry = pwd.getpwnam(profile)
        if entry.pw_uid != uid or entry.pw_dir != home:
            raise ValueError("Sandbox account does not match its durable identity.")
    except KeyError:
        subprocess.run(["groupadd", "--gid", str(uid), profile], check=True, capture_output=True)
        subprocess.run(
            [
                "useradd", "--no-create-home", "--uid", str(uid), "--gid", str(uid),
                "--home-dir", home, "--shell", "/bin/bash", profile,
            ],
            check=True,
            capture_output=True,
        )
        # Public-key-only sshd refuses a locked account on some PAM builds.
        subprocess.run(["usermod", "--password", "*", profile], check=True, capture_output=True)


def validate_public_key(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"ssh-ed25519 [A-Za-z0-9+/]+={0,2}(?: [^\r\n]*)?", value
    ):
        raise ValueError("An Ed25519 public key is required.")
    parts = value.split()
    try:
        blob = base64.b64decode(parts[1], validate=True)
    except binascii.Error as exc:
        raise ValueError("Invalid public key.") from exc
    if len(blob) != 51 or blob[:19] != b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20":
        raise ValueError("Invalid Ed25519 public key.")
    return " ".join(parts[:2])


def _atomic_write_text(path: Path, text: str, mode: int) -> None:
    """Writes text atomically via sibling temp file + fsync + chmod + os.replace so concurrent
    SSH logins never observe truncated `passwd`, `group`, `meta.json`, or `authorized_keys`."""
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    tmp_name = f".{path.name}.tmp-{secrets.token_hex(8)}"
    tmp_path = path.parent / tmp_name
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _acquire_provision_lock() -> int:
    identities = ROOT / ".identities"
    identities.mkdir(mode=0o700, exist_ok=True)
    ordinary_directory(identities)
    lock_path = identities / ".provision.lock"
    lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    return lock_fd


def provision(profile: str, public_key: str) -> dict:
    public_key = validate_public_key(public_key)
    lock_fd = _acquire_provision_lock()
    try:
        workspace = ROOT / profile
        meta = ROOT / ".identities" / f"{profile}.json"
        meta.parent.mkdir(mode=0o700, exist_ok=True)
        ordinary_directory(meta.parent)
        if meta.exists():
            if meta.is_symlink():
                raise ValueError("Invalid identity file.")
            identity = json.loads(meta.read_text(encoding="utf-8"))
            uid = int(identity["uid"])
            if identity["public_key"] != public_key:
                raise ValueError("Sandbox key rotation requires an explicit migration.")
        else:
            if workspace.exists() or workspace.is_symlink():
                raise ValueError("Unmanaged sandbox exists; refusing adoption.")
            used = {
                int(json.loads(p.read_text(encoding="utf-8"))["uid"])
                for p in meta.parent.glob("employee-*.json")
            }
            uid = 20000 + int(profile[-8:], 16) % 1000000000
            while uid in used:
                uid += 1
            identity = {"profile": profile, "uid": uid, "public_key": public_key}
            _atomic_write_text(meta, json.dumps(identity), 0o600)
        account(profile, uid)
        workspace.mkdir(mode=0o700, exist_ok=True)
        ordinary_directory(workspace)
        os.chown(workspace, uid, uid)
        workspace.chmod(0o700)
        entries = [p for p in pwd.getpwall() if PROFILE_RE.fullmatch(p.pw_name)]
        _atomic_write_text(
            TEMPLATE / "etc/passwd",
            "root:x:0:0:root:/root:/bin/bash\n"
            + "".join(f"{p.pw_name}:x:{p.pw_uid}:{p.pw_gid}::{p.pw_dir}:/bin/bash\n" for p in entries),
            0o644,
        )
        _atomic_write_text(
            TEMPLATE / "etc/group",
            "root:x:0:\n" + "".join(f"{p.pw_name}:x:{p.pw_gid}:\n" for p in entries),
            0o644,
        )
        KEYS.mkdir(mode=0o755, parents=True, exist_ok=True)
        KEYS.chmod(0o755)
        key_file = KEYS / profile
        _atomic_write_text(key_file, f"restrict {public_key}\n", 0o644)
        return {
            "ok": True,
            "profile": profile,
            "username": profile,
            "workspace": f"/workspaces/{profile}",
        }
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _workspace_fd(profile: str) -> tuple[int, int, int]:
    workspace = ROOT / profile
    ordinary_directory(workspace)
    entry = pwd.getpwnam(profile)
    fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    info = os.fstat(fd)
    if info.st_uid != entry.pw_uid:
        os.close(fd)
        raise ValueError("Workspace owner does not match profile.")
    return fd, entry.pw_uid, entry.pw_gid


def _drop_privileges(uid: int, gid: int) -> None:
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)


def _open_parent_dir_fd(root_fd: int, parent_parts: tuple[str, ...], create: bool) -> int:
    directory = root_fd
    for part in parent_parts:
        if create:
            try:
                os.mkdir(part, mode=0o700, dir_fd=directory)
            except FileExistsError:
                pass
        child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
        os.close(directory)
        directory = child
    return directory


def _stream_compare_file_to_sha_and_size(fd: int, expected_size: int, expected_sha256: str) -> bool:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        return False
    hasher = hashlib.sha256()
    total = 0
    with os.fdopen(fd, "rb") as existing:
        while True:
            buf = existing.read(CHUNK_BYTES)
            if not buf:
                break
            total += len(buf)
            if total > MAX_BYTES:
                return False
            hasher.update(buf)
    return total == expected_size and hasher.hexdigest() == expected_sha256


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def legacy_artifact(request: dict, profile: str) -> dict:
    path, parts = validate_relative_path(request.get("relative_path"))
    putting = request["action"] == "put"
    data = None
    if putting:
        try:
            data = base64.b64decode(request.get("content_base64", ""), validate=True)
        except (binascii.Error, ValueError, TypeError) as exc:
            raise ValueError("Invalid base64 content.") from exc
        if len(data) > MAX_BYTES:
            raise ValueError("Artifact exceeds the 128 MiB limit.")
    quota_lock_fd = _acquire_profile_quota_lock(profile) if putting else None
    workspace_root_fd, uid, gid = _workspace_fd(profile)
    directory = None
    try:
        _drop_privileges(uid, gid)
        if putting:
            assert data is not None
            current_usage = _dir_usage_bytes_nofollow(workspace_root_fd)
            if current_usage + len(data) > PROFILE_QUOTA_BYTES:
                raise ValueError("Workspace disk quota exceeded.")
        directory = _open_parent_dir_fd(os.dup(workspace_root_fd), parts[:-1], create=putting)
        name = parts[-1]
        if putting:
            assert data is not None
            digest = hashlib.sha256(data).hexdigest()
            temporary = ".petunia-upload-" + secrets.token_hex(16)
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
            try:
                with os.fdopen(fd, "wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                try:
                    os.link(
                        temporary, name,
                        src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False,
                    )
                except FileExistsError:
                    ex_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                    if not _stream_compare_file_to_sha_and_size(ex_fd, len(data), digest):
                        raise ValueError("Artifact exists with different bytes.")
                os.fsync(directory)
            finally:
                try:
                    os.unlink(temporary, dir_fd=directory)
                except FileNotFoundError:
                    pass
            return {
                "ok": True,
                "profile": profile,
                "relative_path": str(path),
                "path": f"/workspaces/{profile}/{path}",
                "size": len(data),
                "sha256": digest,
            }
        else:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError("Only ordinary artifact files can be read.")
                data = source.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Artifact exceeds the 128 MiB limit.")
            return {
                "ok": True,
                "profile": profile,
                "relative_path": str(path),
                "path": f"/workspaces/{profile}/{path}",
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "content_base64": base64.b64encode(data).decode("ascii"),
            }
    finally:
        if directory is not None:
            os.close(directory)
        os.close(workspace_root_fd)
        if quota_lock_fd is not None:
            os.close(quota_lock_fd)


def chunked_put(request: dict, profile: str) -> dict:
    path, parts = validate_relative_path(request.get("relative_path"))
    declared_size = request.get("size")
    if declared_size is not None:
        if type(declared_size) is not int or declared_size < 0 or declared_size > MAX_BYTES:
            raise ValueError("Invalid declared artifact size.")

    quota_lock_fd = _acquire_profile_quota_lock(profile)
    workspace_root_fd, uid, gid = _workspace_fd(profile)
    directory = None
    try:
        _drop_privileges(uid, gid)
        current_usage = _dir_usage_bytes_nofollow(workspace_root_fd)
        if declared_size is not None and current_usage + declared_size > PROFILE_QUOTA_BYTES:
            raise ValueError("Workspace disk quota exceeded.")
        directory = _open_parent_dir_fd(os.dup(workspace_root_fd), parts[:-1], create=True)
        name = parts[-1]
        temporary = ".petunia-upload-" + secrets.token_hex(16)
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        hasher = hashlib.sha256()
        total = 0
        expected_seq = 0
        try:
            _emit({"ok": True, "ready": True, "chunk_bytes": CHUNK_BYTES})
            with os.fdopen(fd, "wb") as output:
                while True:
                    line = sys.stdin.buffer.readline(MAX_CHUNK_LINE_BYTES + 1)
                    if not line:
                        raise ValueError("Unexpected EOF before put_end.")
                    if len(line) > MAX_CHUNK_LINE_BYTES:
                        raise ValueError("Chunk frame exceeds maximum size.")
                    frame = json.loads(line)
                    if not isinstance(frame, dict):
                        raise ValueError("Expected JSON object frame.")
                    act = frame.get("action")
                    if act == "put_chunk":
                        seq = frame.get("seq")
                        if type(seq) is not int or seq != expected_seq:
                            raise ValueError("Out-of-order chunk sequence.")
                        expected_seq += 1
                        b64 = frame.get("data_base64")
                        if not isinstance(b64, str):
                            raise ValueError("Missing chunk base64 payload.")
                        try:
                            raw = base64.b64decode(b64, validate=True)
                        except (binascii.Error, ValueError) as exc:
                            raise ValueError("Invalid chunk base64 payload.") from exc
                        if len(raw) > CHUNK_BYTES:
                            raise ValueError("Chunk exceeds 1 MiB raw limit.")
                        total += len(raw)
                        if total > MAX_BYTES:
                            raise ValueError("Artifact exceeds the 128 MiB limit.")
                        if current_usage + total > PROFILE_QUOTA_BYTES:
                            raise ValueError("Workspace disk quota exceeded.")
                        output.write(raw)
                        hasher.update(raw)
                    elif act == "put_end":
                        end_sha = frame.get("sha256")
                        end_size = frame.get("size")
                        if declared_size is not None and total != declared_size:
                            raise ValueError("Uploaded byte count does not match declared size.")
                        if end_size is not None and (type(end_size) is not int or end_size != total):
                            raise ValueError("Uploaded byte count does not match put_end size.")
                        digest = hasher.hexdigest()
                        if end_sha is not None and (not isinstance(end_sha, str) or end_sha.lower() != digest):
                            raise ValueError("Uploaded SHA-256 checksum mismatch.")
                        output.flush()
                        os.fsync(output.fileno())
                        break
                    else:
                        raise ValueError("Unexpected frame action during chunked upload.")

            digest = hasher.hexdigest()
            try:
                os.link(
                    temporary, name,
                    src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False,
                )
            except FileExistsError:
                ex_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                if not _stream_compare_file_to_sha_and_size(ex_fd, total, digest):
                    raise ValueError("Artifact exists with different bytes.")
            os.fsync(directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass

        return {
            "ok": True,
            "profile": profile,
            "relative_path": str(path),
            "path": f"/workspaces/{profile}/{path}",
            "size": total,
            "sha256": digest,
        }
    finally:
        if directory is not None:
            os.close(directory)
        os.close(workspace_root_fd)
        os.close(quota_lock_fd)


def chunked_get(request: dict, profile: str) -> None:
    path, parts = validate_relative_path(request.get("relative_path"))
    directory, uid, gid = _workspace_fd(profile)
    try:
        _drop_privileges(uid, gid)
        directory = _open_parent_dir_fd(directory, parts[:-1], create=False)
        name = parts[-1]
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as source:
            st = os.fstat(source.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("Only ordinary artifact files can be read.")
            if st.st_size > MAX_BYTES:
                raise ValueError("Artifact exceeds the 128 MiB limit.")
            _emit(
                {
                    "ok": True,
                    "event": "meta",
                    "profile": profile,
                    "relative_path": str(path),
                    "path": f"/workspaces/{profile}/{path}",
                    "size": st.st_size,
                }
            )
            hasher = hashlib.sha256()
            total = 0
            seq = 0
            while True:
                buf = source.read(CHUNK_BYTES)
                if not buf:
                    break
                total += len(buf)
                if total > MAX_BYTES:
                    raise ValueError("Artifact exceeds the 128 MiB limit.")
                hasher.update(buf)
                _emit(
                    {
                        "ok": True,
                        "event": "chunk",
                        "seq": seq,
                        "data_base64": base64.b64encode(buf).decode("ascii"),
                    }
                )
                seq += 1
            _emit(
                {
                    "ok": True,
                    "event": "end",
                    "profile": profile,
                    "relative_path": str(path),
                    "path": f"/workspaces/{profile}/{path}",
                    "size": total,
                    "sha256": hasher.hexdigest(),
                }
            )
    finally:
        os.close(directory)


def _prune_dir_tree_nofollow(parent_fd: int, subdir: str, cutoff_epoch: float) -> int:
    """Bounded-FD iterative O_NOFOLLOW TTL prune with zero shallow depth cutoff.
    Removes expired regular files at any valid workspace depth and rmdirs emptied directories
    post-order while holding strictly O(depth) file descriptors."""
    try:
        dir_fd = os.open(subdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except (FileNotFoundError, NotADirectoryError, OSError):
        return 0
    removed = 0
    try:
        root_names = os.listdir(dir_fd)
    except OSError:
        os.close(dir_fd)
        return 0
    # Stack entries: (dir_fd, iterator_of_names, parent_fd_for_rmdir_or_None, dir_name_or_None)
    stack: list[tuple[int, object, int | None, str | None]] = [
        (dir_fd, iter(root_names), None, None)
    ]
    try:
        while stack:
            cur_fd, name_iter, rmdir_parent_fd, rmdir_name = stack[-1]
            try:
                name = next(name_iter)
            except StopIteration:
                stack.pop()
                os.close(cur_fd)
                if rmdir_parent_fd is not None and rmdir_name is not None:
                    try:
                        os.rmdir(rmdir_name, dir_fd=rmdir_parent_fd)
                    except OSError:
                        pass
                continue
            if name in {".", ".."}:
                continue
            try:
                st = os.lstat(name, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.EMFILE, errno.ENFILE):
                    raise
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISREG(st.st_mode):
                if st.st_mtime <= cutoff_epoch:
                    try:
                        os.unlink(name, dir_fd=cur_fd)
                        removed += 1
                    except OSError:
                        pass
            elif stat.S_ISDIR(st.st_mode):
                try:
                    child_fd = os.open(
                        name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd
                    )
                except OSError as exc:
                    if exc.errno in (errno.EMFILE, errno.ENFILE):
                        raise
                    continue
                try:
                    child_names = os.listdir(child_fd)
                except OSError as exc:
                    os.close(child_fd)
                    if exc.errno in (errno.EMFILE, errno.ENFILE):
                        raise
                    continue
                stack.append((child_fd, iter(child_names), cur_fd, name))
    finally:
        for fd, _, _, _ in stack:
            try:
                os.close(fd)
            except OSError:
                pass
    return removed


def prune(request: dict, profile: str) -> dict:
    def _ttl(key: str, default: int) -> int:
        val = request.get(key, default)
        if type(val) is not int or val < 0:
            raise ValueError(f"Invalid TTL for {key}.")
        return val

    token_ttl = _ttl("token_ttl_secs", 300)
    tmp_ttl = _ttl("tmp_ttl_secs", 3600)
    inputs_ttl = _ttl("inputs_ttl_secs", 7 * 86400)
    now = time.time()

    directory, uid, gid = _workspace_fd(profile)
    try:
        _drop_privileges(uid, gid)
        removed_tokens = _prune_dir_tree_nofollow(directory, ".tokens", now - token_ttl)
        removed_tmp = _prune_dir_tree_nofollow(directory, ".tmp", now - tmp_ttl)
        removed_inputs = _prune_dir_tree_nofollow(directory, "inputs", now - inputs_ttl)
        # Also clean stale interrupted `.petunia-upload-*` temp files in workspace root.
        removed_uploads = 0
        for name in os.listdir(directory):
            if not name.startswith(".petunia-upload-"):
                continue
            try:
                st = os.lstat(name, dir_fd=directory)
                if stat.S_ISREG(st.st_mode) and st.st_mtime <= now - tmp_ttl:
                    os.unlink(name, dir_fd=directory)
                    removed_uploads += 1
            except OSError:
                continue
        return {
            "ok": True,
            "profile": profile,
            "removed_tokens": removed_tokens,
            "removed_tmp": removed_tmp + removed_uploads,
            "removed_inputs": removed_inputs,
            "workspace_bytes": _dir_usage_bytes_nofollow(directory),
            "profile_quota_bytes": PROFILE_QUOTA_BYTES,
        }
    finally:
        os.close(directory)


def main() -> int:
    os.umask(0o077)
    try:
        raw = sys.stdin.buffer.readline(MAX_BYTES * 2 + 1)
        if len(raw) > MAX_BYTES * 2:
            raise ValueError("Request too large.")
        if not raw:
            raise ValueError("Empty request.")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("Expected an object.")

        action = request.get("action") or request.get("op")
        if action == "hello":
            _emit(
                {
                    "ok": True,
                    "protocol": "petunia-sandbox-control-v2",
                    "chunked": True,
                    "prune": True,
                    "max_raw": MAX_BYTES,
                    "chunk_bytes": CHUNK_BYTES,
                    "profile_quota_bytes": PROFILE_QUOTA_BYTES,
                }
            )
            return 0

        profile = profile_name(request.get("profile"))
        if action == "provision":
            with (ROOT / ".provision.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = provision(profile, request.get("public_key"))
            _emit(result)
        elif action in {"put", "get"}:
            _emit(legacy_artifact(request, profile))
        elif action == "put_begin":
            _emit(chunked_put(request, profile))
        elif action == "get_begin":
            chunked_get(request, profile)
        elif action == "prune":
            _emit(prune(request, profile))
        else:
            raise ValueError("Unsupported sandbox action.")
        return 0
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        # Never return arbitrary subprocess stderr or employee file contents.
        message = str(exc) if isinstance(exc, ValueError) else "Sandbox operation failed."
        _emit({"ok": False, "error": message})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
