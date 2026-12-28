# `petunia-core`

Standalone, stateless, company-agnostic enterprise AI agent harness in Rust.

- **One compiled binary + PostgreSQL:** `--role all|api|worker` plus standalone `migrate` pre-deploy command.
- **Model-agnostic:** Native OpenAI Responses, Anthropic Messages, Google Gemini, and OpenRouter Responses adapters with truthful native cache-read, cache-write TTL, and reasoning token accounting.
- **Crash-safe side effects:** Hybrid claim-before-write ledger (`effect_claims` + `effect_claim_attempts`), stable idempotency keys, per-credential fragile-API lane guards, and structured operator reconciliation.
- **Isolated execution:** Pure-Rust `russh` client talking to an immutable per-user SSH chroot sandbox (`petunia-sandbox`) behind a pluggable `SandboxBackend` trait, plus multi-MCP Streamable HTTP packs (`rmcp`).
- **Built-in governance:** Durable Postgres event log, live SSE (`Last-Event-ID`), mid-run `steer`/`cancel`, bounded read-only subagents, taint-gated async memory/skill review, and an embedded Preact admin UI.

See [`SPEC.md`](SPEC.md) for the complete architecture, schema, and build phases.

## License

Dual-licensed under **MIT OR Apache-2.0** ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).
See [`TRADEMARKS.md`](TRADEMARKS.md) for naming guidelines.
