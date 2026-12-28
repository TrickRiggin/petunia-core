# Contributing to `petunia-core`

## Licensing (Inbound = Outbound)

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in `petunia-core` is dual-licensed under **MIT OR Apache-2.0** (`LICENSE-MIT` and
`LICENSE-APACHE`), without any additional terms or conditions.

## Developer Certificate of Origin (DCO)

Every commit must include a `Signed-off-by:` line (`git commit -s`) certifying the
[Developer Certificate of Origin 1.1](https://developercertificate.org/).

## Repository Hygiene

- `petunia-core` is strictly company-agnostic. Never commit customer names, private domains,
  credentials, internal URLs, or proprietary MCP packs.
- Run `cargo test --workspace` and `cargo deny check` before submitting changes.
