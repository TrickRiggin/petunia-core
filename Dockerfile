# SPDX-License-Identifier: MIT OR Apache-2.0
# Multi-stage production Dockerfile for `petunia-core` (`SPEC.md` §11):
#   1. Builds the embedded Preact + TypeScript + Vite Governance SPA (`ui/dist`)
#   2. Compiles statically-linked-TLS pure-Rust `petunia-core` & `petunia-pack-m365` via `cargo-chef`
#   3. Ships a minimal non-root `gcr.io/distroless/cc-debian12:nonroot` runtime image

# --- Stage 1: Embedded Governance UI build (pinned Node 22 Bookworm slim) ---
FROM node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS ui-builder
WORKDIR /app/ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
RUN npm run build

# --- Stage 2: Cargo Chef planner (pinned Rust 1.100.1 on Debian 12 Bookworm) ---
FROM lukemathwalker/cargo-chef:latest-rust-1-bookworm@sha256:6d9504e5ce87e572bfd4f624899d3179c00206b2e7b02d9e03c332c6a17d384b AS chef
WORKDIR /app

FROM chef AS planner
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY packs ./packs
RUN cargo chef prepare --recipe-path recipe.json

# --- Stage 3: Cached dependency build + Rust release binaries ---
FROM chef AS builder
COPY --from=planner /app/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY packs ./packs
COPY --from=ui-builder /app/ui/dist ./ui/dist
RUN cargo build --release --locked --bin petunia-core --bin petunia-pack-m365

# --- Stage 4a: Optional minimal nonroot runtime for `packs/m365` (pinned distroless) ---
FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f AS m365-pack
COPY --from=builder /app/target/release/petunia-pack-m365 /usr/local/bin/petunia-pack-m365
USER nonroot:nonroot
EXPOSE 8090
ENTRYPOINT ["/usr/local/bin/petunia-pack-m365"]

# --- Stage 4b: Minimal nonroot runtime for `petunia-core` (default target, pinned distroless) ---
FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f AS runtime
COPY --from=builder /app/target/release/petunia-core /usr/local/bin/petunia-core
USER nonroot:nonroot
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/petunia-core"]
CMD ["serve"]
