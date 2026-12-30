# `petunia-core` Agent Guidance

`petunia-core` (`trickriggin/petunia-core`, dual-licensed `MIT OR Apache-2.0`) is a standalone, company-agnostic enterprise AI agent harness in Rust. [`SPEC.md`](SPEC.md) owns the workspace architecture, Postgres schema, and crate contracts; [`CONTRIBUTING.md`](CONTRIBUTING.md) owns licensing and DCO rules.

## Public and company-agnostic boundary

This repository is public open-core reused across multiple companies. Keep customer names, private domains, internal URLs, credentials, and proprietary company packs out of tracked files and tests (`local-notes/` stays gitignored).

## Security without strangulation

Keep real security boundaries hard and mechanical: verified sender and role authority, fail-closed sandbox isolation, claim-before-write idempotency on external mutations, secret redaction, and untrusted-content isolation.

Do not strangle day-to-day usability in the name of theoretical safety. Never silently add unrequested guardrails, blanket manual-approval or quarantine walls, undocumented caps, regex vetoes, or broad bans that Austin did not ask for.

- **Separate real external risk from clean employee work:** Untrusted external inputs, detected prompt-injection/risk flags, or attempts to overwrite confirmed facts merit quarantine or human review. Routine preferences and clean work from verified company staff should work automatically without forcing an admin to hand-approve normal usage.
- **Surface tradeoffs instead of locking features down:** If a security review raises a theoretical edge case whose mitigation would cripple normal operation, explain the tradeoff explicitly to Austin and let him make the call rather than silently neutering the feature behind a manual gate.
- **Delete cautions that no longer earn their keep:** When a guardrail costs more usability than real risk it prevents, remove or narrow it to the actual threat boundary.

## Verification and git

- Check `git status --short --branch` first and preserve unrelated dirty or untracked work.
- Every commit requires a DCO sign-off (`git commit -s`) per [`CONTRIBUTING.md`](CONTRIBUTING.md). Commit and push directly to `main` once verified unless asked for a branch or pre-push review.
- Run `cargo clippy --workspace --all-targets -- -D warnings`, `cargo deny check`, and `cargo test --workspace` before shipping.
- Scripted SSE cassettes and mocks prove wire parsing, not live provider behavior. When changing provider request/response codecs, verify against real provider endpoints (or report honestly if live verification was not run).
- Keep tests scoped to real contracts and failure modes rather than brittle phrasing or internal structure.
