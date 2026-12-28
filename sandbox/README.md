# Petunia Isolated SSH Chroot Sandbox

Company-agnostic companion workspace image for `petunia-core` (`MIT OR Apache-2.0`).

- **No KVM / no privileged mounts required:** Runs inside standard rootless/unprivileged container platforms (e.g., Railway, Fly, Docker).
- **Per-user isolation:** Every user gets a deterministic `employee-<20hex>` Unix UID and a `0700` home inside a shared immutable `/opt/petunia/rootfs` chroot with no `/proc` or `/sys`.
- **Wire protocol:** Backward-compatible with legacy single-line `provision`/`put`/`get` over `petunia-control`, plus upgraded `hello`, 1 MiB streaming chunked `put_begin`/`get_begin`, and O_NOFOLLOW layered TTL `prune`.
