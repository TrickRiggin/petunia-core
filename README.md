# `petunia-core`

Standalone, stateless, company-agnostic enterprise AI agent harness in Rust.

- **One compiled binary + PostgreSQL:** `--role all|api|worker` plus standalone `migrate` pre-deploy command.
- **Model-agnostic:** Native OpenAI Responses, Anthropic Messages, Google Gemini, and OpenRouter Responses adapters with truthful native cache-read, cache-write TTL, and reasoning token accounting.
- **Crash-safe side effects:** Hybrid claim-before-write ledger (`effect_claims` + `effect_claim_attempts`), stable idempotency keys, per-credential fragile-API lane guards, and structured operator reconciliation.
- **Isolated execution:** Pure-Rust `russh` client talking to an immutable per-user SSH chroot sandbox (`petunia-sandbox`) behind a pluggable `SandboxBackend` trait, plus multi-MCP Streamable HTTP packs (`rmcp`).
- **Built-in channels & governance:** Generic HTTP intake (`POST /v1/requests`), optional M365 Graph delta mail poller (RFC 3834 auto-reply & external-taint gated), optional Teams Bot webhook (8-check RS256 JWKS + durable `channel_outbox`), claim-based Cron scheduler, taint-gated async cheap-model reviewer, durable Postgres SSE (`Last-Event-ID`), and an embedded Preact admin UI (`/admin`).
- **Reusable M365 MCP pack (`packs/m365`):** Least-privilege Exchange RBAC + SharePoint `Sites.Selected` Streamable HTTP server with startup broad-scope refusal and conflict-safe 320 KiB chunked uploads.

See [`SPEC.md`](SPEC.md) for the complete architecture, schema, and build phases.

## Quickstart

### 1. Run PostgreSQL Migrations (Pre-Deploy)

```bash
export PETUNIA_DATABASE_URL="postgres://petunia:petunia@127.0.0.1:5432/petunia"
cargo run --release --bin petunia-core -- migrate
```

### 2. Run `petunia-core` (`all`, `api`, or `worker`)

Copy [`config.example.toml`](config.example.toml) to `config.toml`, configure your provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`) and admin auth (`PETUNIA_ADMIN_TOKEN` or Cloudflare Access), then start:

```bash
cargo run --release --bin petunia-core -- serve \
  --config config.toml \
  --role all
```

Optional Hermes v1.1.1 drop-in compatibility shim:

```bash
cargo run --release --bin petunia-core -- serve \
  --config config.toml \
  --role all \
  --compat-hermes
```

### 3. Build the Embedded Governance UI (`ui/`)

The prebuilt static assets in `ui/dist/` are embedded into `petunia-core` via `rust-embed`. To rebuild after editing `ui/src/`:

```bash
cd ui && npm ci && npm run build
```

### 4. Production Multi-Stage Docker Builds

Build the non-root distroless `petunia-core` runtime image (default target):

```bash
docker build -t petunia-core:latest .
```

Build the companion least-privilege `packs/m365` MCP server image (`--target m365-pack`, configured via [`packs/m365/config.example.toml`](packs/m365/config.example.toml)):

```bash
docker build --target m365-pack -t petunia-pack-m365:latest .
```

Build the companion SSH chroot sandbox image (`sandbox/Dockerfile`):

```bash
docker build -f sandbox/Dockerfile -t petunia-sandbox:latest .
```

## Development & Verification

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check --hide-inclusion-graph
cargo test --workspace
```

## License

Dual-licensed under **MIT OR Apache-2.0** ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).
See [`TRADEMARKS.md`](TRADEMARKS.md) for naming guidelines.
