# `petunia-core` — Technical Build Specification

**Status:** Approved `v1.1` build spec (incorporating 20-slice prior-art audit)  
**Repository:** `trickriggin/petunia-core` (public open-core, `MIT OR Apache-2.0`)  
**Language & Runtime:** Rust (stable, Tokio async), PostgreSQL 16+, companion isolated SSH chroot sandbox (`petunia-sandbox`), pluggable Streamable HTTP MCP tool packs.

---

## 1. Purpose & Design Goals

`petunia-core` is a standalone, stateless, company-agnostic enterprise AI agent harness. It replaces multi-service Python/SQLite agent gateways and polling workers with **one compiled Rust binary backed by PostgreSQL**, cleanly separating:

1. **Runtime (`petunia-core`)** — stateless HTTP intake, durable Postgres queue with lease fencing, model-agnostic inference loop, byte-stable prompt caching, token-budgeted compaction with deterministic state pins, safe-boundary `steer`/`cancel`, bounded read-only subagent fan-out, hybrid claim-before-write ledger with per-credential lane breakers, exact native token/TTL accounting, taint-gated async memory/skill review, and Governance API/SSE + embedded Preact SPA.
2. **Execution Sandbox (`petunia-sandbox`)** — root-owned immutable SSH chroot behind a `SandboxBackend` trait with per-user Unix UID isolation, `0700` homes, no `/proc`/`/sys`, zero long-lived SaaS credentials, egress controls, and a `petunia-control` bridge supporting 1 MiB chunked transfers + layered TTL pruning.
3. **Credentialed Tool Plane (MCP Packs)** — one or more external Streamable HTTP MCP servers (`rmcp` dual-era `2026-07-28` / `2025-11-25`) holding all SaaS/ERP/email/document credentials, role-scoped resource policies, and optional broker-native receipts.

### Non-Negotiable Principles

- **Zero model lock-in:** OpenAI Responses, Anthropic Messages, Google Gemini, and OpenRouter Responses sit behind one `ModelProvider` trait implemented as four thin native `reqwest` adapters. Switching models or providers is a config change—zero rollback scripts or stale per-profile SQLite pins.
- **Truthful native usage accounting:** Every LLM call (`main`, `compaction`, `review`, `subagent`—including failed, cancelled, and timed-out turns) logs normalized counters, `usage_status` (`exact | partial | unavailable`), provider-native cache-write TTL buckets (`5m/1h`, `30m/12h`), `cost_completeness`, and `raw_usage JSONB`. Missing usage on cancelled streams is recorded as `NULL`/`unavailable`, never fabricated as `0`.
- **One deployment + one Postgres DB per company:** Same compiled binary and container image everywhere; zero cross-company tables, zero shared secrets, clean M&A / client handoff boundary.
- **Low-friction, crash-safe writes:** Reversible operational writes never nag staff with confirmation prompts; they are fenced and claimed in Postgres before execution with stable provider idempotency keys and auditable receipts. Only explicitly marked `irreversible` / `delete` tools require an action-bound cryptographic confirmation challenge (`CONFIRM <sha256>`) evaluated *before* dispatch.
- **Zero SaaS credentials in the worker or sandbox:** Tool-plane SaaS credentials stay inside credentialed MCP packs. Optional inbound mail/Teams channel listeners run only on the ingress edge (`--role api` / `all`) with separate minimal read-only intake credentials.
- **Strictly company-agnostic core:** Zero hardcoded company names, domains, ERP schemas, or business rules in `petunia-core`.

---

## 2. System Architecture & Production Ops

```mermaid
flowchart LR
    subgraph Channels["Inbound Channels (Edge / --role api)"]
        MAIL["M365 Graph Delta Poller\n(Dedicated Read-Only Cred)"]
        TEAMS["Teams Bot Webhook\n(8-Check RS256 JWT + Outbox)"]
        CRON["Claim-Based Scheduler"]
        EXT["External Intake Bridge"]
    end

    subgraph Core["petunia-core (Single Rust Binary: --role all|api|worker + migrate)"]
        API["Axum HTTP Intake, Governance JSON/SSE & Embedded Preact SPA"]
        COMPAT["Optional --compat-hermes HTTP Shim"]
        QUEUE["Direct sqlx State Machine + Lease Fencing + LISTEN Doorbell"]
        ENGINE["Agent Loop + Safe-Boundary Steer/Cancel + Compaction + Read-Only Subagents"]
        REVIEW["Taint-Gated Async Cheap-Model Reviewer"]
        PROVIDERS["4 Thin Native ModelProvider Adapters (OpenAI/Anthropic/Gemini/OpenRouter)"]
    end

    subgraph State["PostgreSQL (1 DB per company)"]
        DB[("users, conversations, requests, runs, run_signals,\ntranscripts, tool_calls, effect_claims, effect_claim_attempts,\ncredential_lane_guards, admin_events, channel_outbox,\nuser_memory, user_skills, company_skills, skill_proposals,\nai_usage, scheduled_jobs")]
    end

    subgraph Execution["Isolated Execution & Credentialed Tool Plane"]
        SANDBOX["SandboxBackend (default: petunia-sandbox via russh 0.67.1)"]
        MCP1["packs/m365 (rmcp Streamable HTTP, Sites.Selected, Exchange RBAC)"]
        MCP2["Private Company MCP Pack(s) / Existing Smart Broker"]
    end

    MAIL & TEAMS & CRON & EXT --> API
    API --> DB
    COMPAT --> DB
    DB <--> QUEUE
    QUEUE --> ENGINE
    ENGINE --> PROVIDERS
    ENGINE --> SANDBOX
    ENGINE --> MCP1
    ENGINE --> MCP2
    ENGINE --> DB
    DB --> REVIEW
    REVIEW --> PROVIDERS
    REVIEW --> DB
    DB -. "NOTIFY doorbell + admin_events tail" .-> API
```

### Binary Subcommands & Role Modes

- **`petunia-core migrate`:** Standalone pre-deploy migration command (runs `sqlx::migrate!` under an advisory lock and exits immediately—avoids SQLx failed-migration advisory-lock leaks in long-lived server processes). Normal `serve` startup verifies schema version read-only and refuses to start on mismatch.
- **`petunia-core serve --role all|api|worker`** (also `PETUNIA_ROLE`):
  - `all` *(default)*: HTTP intake, optional channel adapters, Governance API/SSE + embedded SPA, Postgres worker loop, async reviewer, cron scheduler, sandbox janitor.
  - `api`: Edge HTTP intake, channel webhooks/pollers, Governance API/SSE + embedded SPA (zero LLM keys, zero sandbox/MCP egress).
  - `worker`: Private Postgres worker loop, LLM adapters, MCP packs, sandbox execution, async reviewer, cron scheduler (zero public listener).

### Container, Pool & SIGTERM Drain Rules

- **Image build:** Multi-stage `cargo-chef` + pinned Rust toolchain on Debian bookworm, runtime on `gcr.io/distroless/cc-debian12:nonroot` (or `debian:bookworm-slim`), glibc (not naive static musl), `lto = "thin"`, `codegen-units = 1`, `panic = "unwind"`, single unified `rustls` crypto provider (`ring`) across `sqlx`, `reqwest`, `russh`, and `rmcp`.
- **SIGTERM graceful step drain:** Stop claiming new runs immediately, finish the **current step** (or abort non-mutating stream cleanly), persist checkpoint/usage, release lease if cleanly paused, and exit before `RAILWAY_DEPLOYMENT_DRAINING_SECONDS` (never rely on Railway's `0s` default or deprecated `railway.toml`; configure drain timeout in platform service/IaC settings). Never try to hold a container open for a 45-minute run.
- **Postgres pool hygiene:** Reserve one dedicated non-pooled connection for `PgListener` (never route through transaction-mode PgBouncer); keep heartbeat tasks on their own pool headroom separate from worker execution; treat `NOTIFY` strictly as a wakeup doorbell and always re-scan Postgres after `LISTEN` and after every reconnect.

---

## 3. Workspace & Crate Layout (`trickriggin/petunia-core`)

```text
petunia-core/
├── LICENSE-MIT                     # MIT License
├── LICENSE-APACHE                  # Apache-2.0 License
├── TRADEMARKS.md                   # Name/mark protection for forks
├── CONTRIBUTING.md                 # DCO sign-off & inbound=outbound policy
├── deny.toml                       # cargo-deny license/advisory guard (blocks GPL/AGPL/BSL)
├── README.md                       # Quickstart, architecture, commercial boundary
├── SPEC.md                         # This specification
├── Cargo.toml                      # Rust workspace manifest (`license = "MIT OR Apache-2.0"`)
├── config.example.toml             # Complete annotated deployment config
├── crates/
│   ├── petunia-types/              # Shared domain types, AuthorityRank, Usage, Outcomes, Config
│   ├── petunia-db/                 # sqlx Postgres pool, migrations, triggers, UserScope repos, LISTEN
│   ├── petunia-providers/          # 4 thin native reqwest adapters + shared SSE parser + Origin replay
│   ├── petunia-mcp/                # rmcp 3.17.0 adapter, 64-char names, read cache/coalesce, locked args
│   ├── petunia-sandbox/            # SandboxBackend trait + russh 0.67.1 + chunked/legacy petunia-control
│   ├── petunia-engine/             # Agent loop, frozen prefix, compaction, steer/cancel, subagents, review
│   ├── petunia-channels/           # M365 Graph delta mail poller, Teams Bot 8-check JWT, outbox, Cron
│   ├── petunia-compat-hermes/      # Optional --compat-hermes HTTP shim (Hermes v1.1.1 Runs API)
│   └── petunia-server/             # Binary CLI (`serve`, `migrate`), Axum API/SSE, embedded Preact SPA
├── ui/                             # Preact + TypeScript + Vite Governance SPA (embedded via rust-embed)
├── sandbox/                        # Companion petunia-sandbox image (Dockerfile, start.py, control.py + chunk/prune)
├── packs/
│   └── m365/                       # Reusable rmcp Streamable HTTP pack (Sites.Selected, Exchange RBAC)
└── tests/                          # Disposable-Postgres, barrier fault-injection, wire-cassette & Docker tests
```

### Core Rust Dependencies

| Concern | Crate | Notes |
|---|---|---|
| Async runtime | `tokio` (`rt-multi-thread`, `sync`, `time`, `signal`, `net`) | Multi-threaded runtime, `CancellationToken`, `broadcast` |
| HTTP server / SSE | `axum`, `tower-http`, `rust-embed` | Intake API, Governance JSON/SSE (compression explicitly disabled on SSE routes), embedded SPA |
| Database | `sqlx` (`postgres`, `runtime-tokio`, `tls-rustls-ring`, `migrate`, `json`, `chrono`, `uuid`) | Direct ~300-LOC state machine, `PgListener`, `.sqlx/` offline CI |
| HTTP client | `reqwest` (`rustls-tls`, `json`, `stream`, aligned with `rmcp` 0.13) | Shared provider SSE streaming, MCP client, Graph ingress |
| MCP SDK | `rmcp` (`3.17.x`, `client`/`server`, `transport-streamable-http-*`) | Official dual-era SDK (`2026-07-28` + `2025-11-25`) wrapped in thin timeout/header adapter |
| SSH client | `russh = "=0.67.1"` (`ring`, `cipher-aes-gcm`, `cipher-aes-ctr`, `kex-ecdh`) | Pure Rust SSH2 with rekey host-key pin & unread-channel flow fix; uses built-in `russh::keys` (no `russh-keys`) |
| Crypto / Auth | `hmac`, `sha2`, `jsonwebtoken`, `subtle`, `rand`, `base64`, `aes-gcm` | Constant-time bearer checks, HMAC profile keys, Teams RS256 JWKS, at-rest key encryption, `CONFIRM` digests |
| Observability | `tracing`, `tracing-subscriber`, optional `sentry` | Structured JSON spans with `run_id`/`request_id`; automatic secret redaction |

---

## 4. PostgreSQL Schema (`petunia-db`)

Managed via versioned `sqlx` migrations executed by `petunia-core migrate`. Every user-scoped repository query runs through a typed `UserScope` handle enforcing `user_email` filtering at the storage boundary.

### Core Tables

1. **`users`**
   - `email TEXT PRIMARY KEY` (normalized lowercase), `display_name TEXT`, `authority TEXT NOT NULL CHECK (authority IN ('employee','executive','admin'))`, `authority_rank SMALLINT NOT NULL CHECK (authority_rank IN (10,20,30))` *(10=employee, 20=executive, 30=admin — NEVER lexical text comparison!)*, `status TEXT NOT NULL CHECK (status IN ('active','disabled'))`, `sandbox_profile TEXT UNIQUE NOT NULL` (`employee-<sha256(email)[:20]>`), `sandbox_ssh_private_key_enc BYTEA`, `sandbox_ssh_public_key TEXT`, `soul_markdown TEXT`, `preferences JSONB NOT NULL DEFAULT '{}'`, timestamps.
   - `disabled` users are rejected at ingress, worker claim, signal consumption, MCP resolution, and `--compat-hermes` enrollment (`409`).

2. **`conversations`**
   - `conversation_id UUID PRIMARY KEY`, `channel TEXT NOT NULL`, `external_key TEXT NOT NULL`, `user_email TEXT NOT NULL REFERENCES users(email)`, `prompt_epoch BIGINT NOT NULL DEFAULT 1`, `frozen_system_hash TEXT`, `frozen_request_shape JSONB`, `frozen_tool_contract_hash TEXT`, `frozen_memory_snapshot TEXT`, `frozen_skills_index JSONB`, `last_prompt_tokens BIGINT`, `last_usage_epoch BIGINT`, `last_usage_at TIMESTAMPTZ`, `metadata JSONB NOT NULL DEFAULT '{}'`, timestamps.
   - `UNIQUE (channel, external_key, user_email)`.
   - `prompt_epoch` increments only on explicit refresh triggers (admin/reviewer memory or skill change between runs, authority change, model/effort/tool-contract change, or compaction)—never mid-turn.

3. **`requests`**
   - `request_id TEXT PRIMARY KEY`, `conversation_id UUID REFERENCES conversations(conversation_id)`, `channel TEXT NOT NULL`, `source_message_id TEXT UNIQUE NOT NULL`, `user_email TEXT NOT NULL`, `authority_snapshot TEXT NOT NULL`, `subject TEXT`, `initial_user_message TEXT NOT NULL`, `initial_user_blocks JSONB` *(optional validated multimodal `Text`/`Image` block array persisted at admission via migration `0005_multimodal_initial_blocks.sql`)*, `source_capture JSONB NOT NULL`, `source_capture_sha256 TEXT NOT NULL`, `ingested_untrusted_external BOOLEAN NOT NULL DEFAULT false`, `status TEXT NOT NULL CHECK (status IN ('queued','running','completed','partial','blocked','failed','cancelled','waiting_confirmation','reconciliation_required','unauthorized','ignored'))`, `blocked_reason TEXT`, `work_outcome JSONB`, `delivery_receipt JSONB`, `continuation_of TEXT REFERENCES requests(request_id)`, `superseded_by TEXT REFERENCES requests(request_id)`, timestamps.
   - **Immutability trigger:** forbids modifying `source_capture`, `source_capture_sha256`, or `initial_user_blocks` after insert.

4. **`runs`**
   - `run_id UUID PRIMARY KEY`, `request_id TEXT NOT NULL REFERENCES requests(request_id)`, `conversation_id UUID NOT NULL REFERENCES conversations(conversation_id)`, `parent_run_id UUID REFERENCES runs(run_id)`, `run_kind TEXT NOT NULL CHECK (run_kind IN ('primary','subagent'))`, `user_email TEXT NOT NULL`, `authority TEXT NOT NULL`, `authority_rank SMALLINT NOT NULL`, `status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed','cancelled','waiting_confirmation','reconciliation_required'))`, `priority INT NOT NULL DEFAULT 0`, `opaque_context_handle_sha256 TEXT UNIQUE`, `opaque_context_expires_at TIMESTAMPTZ`, `lease_owner TEXT`, `lease_epoch BIGINT NOT NULL DEFAULT 0`, `lease_expires_at TIMESTAMPTZ`, `turn_count INT NOT NULL DEFAULT 0`, `attempt_count INT NOT NULL DEFAULT 0`, `model_override TEXT`, `final_output TEXT`, `final_outcome JSONB`, `error JSONB`, timestamps.
   - **Per-user FIFO concurrency guard:** Partial unique index `UNIQUE (user_email) WHERE status = 'running' AND run_kind = 'primary'` + FIFO ordering predicate on claim (`ORDER BY priority DESC, created_at ASC`).
   - **Lease fencing:** Every heartbeat, signal consumption, claim mutation, and terminal write checks `WHERE run_id = $1 AND lease_epoch = $2 AND lease_owner = $3 AND status = 'running'` using DB `now()`. Workers self-abort before local deadline / failed heartbeat.

5. **`run_signals`**
   - `signal_id BIGSERIAL PRIMARY KEY`, `run_id UUID NOT NULL REFERENCES runs(run_id)`, `expected_run_id UUID NOT NULL`, `idempotency_key TEXT`, `signal_type TEXT NOT NULL CHECK (signal_type IN ('steer','cancel'))`, `sender_email TEXT NOT NULL`, `payload JSONB NOT NULL DEFAULT '{}'`, `status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','applied','rejected_stale','superseded_by_cancel'))`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `consumed_at TIMESTAMPTZ`, `consumed_turn_index INT`.
   - `UNIQUE (run_id, idempotency_key) WHERE idempotency_key IS NOT NULL`.
   - Emits `pg_notify('petunia_signals', run_id::text)`.

6. **`transcripts`** *(strictly append-only)*
   - `seq BIGSERIAL PRIMARY KEY`, `conversation_id UUID NOT NULL REFERENCES conversations(conversation_id)`, `run_id UUID NOT NULL REFERENCES runs(run_id)`, `run_kind TEXT NOT NULL CHECK (run_kind IN ('primary','subagent'))`, `turn_index INT NOT NULL`, `role TEXT NOT NULL CHECK (role IN ('user','assistant','tool_call','tool_result','steer','compaction_checkpoint','system_note'))`, `content JSONB NOT NULL`, `provider_metadata JSONB` *(tagged `{provider, api, model, response_id, raw_replay_items, provider_call_id, request_prefix_hash}`)*, `token_estimate INT`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`.
   - **Immutability trigger:** forbids `UPDATE` and `DELETE`.
   - **Primary context isolation:** Active primary-run prompt reconstruction filters strictly `WHERE conversation_id = $1 AND run_kind = 'primary'`—child subagent transcripts never enter parent context.

7. **`compaction_checkpoints`** *(linked to append-only `transcripts`)*
   - `checkpoint_id UUID PRIMARY KEY`, `conversation_id UUID NOT NULL REFERENCES conversations(conversation_id)`, `run_id UUID NOT NULL REFERENCES runs(run_id)`, `transcript_seq BIGINT NOT NULL REFERENCES transcripts(seq)`, `prompt_epoch BIGINT NOT NULL`, `covers_through_seq BIGINT NOT NULL`, `first_kept_seq BIGINT NOT NULL`, `schema_version INT NOT NULL DEFAULT 1`, `summary JSONB NOT NULL`, `pinned_state JSONB NOT NULL` *(deterministic Postgres snapshot of active claims, completed receipts, pending confirmations, workspace file paths)*, `tokens_before BIGINT`, `tokens_after BIGINT`, `usage_id UUID`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`.
   - **Reconstruction rule:** Active window loads `[latest checkpoint summary + pinned_state] + transcripts WHERE run_kind = 'primary' AND seq >= first_kept_seq AND role <> 'compaction_checkpoint'`, guaranteeing preserved verbatim tail rows are never dropped and repeated compaction never re-summarizes already-covered rows.

8. **`tool_calls`** *(strictly append-only)*
   - `tool_call_id TEXT PRIMARY KEY`, `run_id UUID NOT NULL REFERENCES runs(run_id)`, `turn_index INT NOT NULL`, `mcp_server TEXT`, `canonical_tool_id TEXT NOT NULL`, `external_tool_name TEXT NOT NULL`, `arguments JSONB NOT NULL`, `arguments_sha256 TEXT NOT NULL`, `effect_class TEXT NOT NULL CHECK (effect_class IN ('read','write','irreversible','final_reply'))`, `status TEXT NOT NULL CHECK (status IN ('succeeded','failed','waiting_confirmation','reconciliation_required','denied','aborted_synthetic'))`, `safe_output JSONB`, `safe_error JSONB`, `effect_claim_id TEXT`, `duration_ms INT`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`.
   - **Immutability trigger:** forbids `UPDATE` and `DELETE`.

9. **`effect_claims`** & **`effect_claim_attempts`** *(hybrid claim-before-write ledger)*
   - `effect_claims`: `effect_claim_id TEXT PRIMARY KEY` *(stable logical `Idempotency-Key` sent to upstream)*, `run_id UUID NOT NULL REFERENCES runs(run_id)`, `request_id TEXT NOT NULL REFERENCES requests(request_id)`, `effect_key TEXT NOT NULL` *(logical op key; for `final_reply`, scoped to `(request_id, channel, target)` so continuations cannot double-send)*, `canonical_tool_id TEXT NOT NULL`, `arguments_sha256 TEXT NOT NULL`, `UNIQUE (run_id, effect_key)`, `ownership_mode TEXT NOT NULL CHECK (ownership_mode IN ('engine','broker_passthrough'))`, `status TEXT NOT NULL CHECK (status IN ('pending_confirmation','claimed','dispatching','retryable','reconciliation_required','completed','failed','not_executed'))`, `external_receipt_id TEXT`, `provider_mutation_count INT`, `outbound_message_count INT`, `safe_output JSONB`, `safe_error JSONB`, `confirmation_challenge JSONB`, `resolution JSONB`, timestamps.
   - `effect_claim_attempts`: `attempt_id BIGSERIAL PRIMARY KEY`, `effect_claim_id TEXT NOT NULL REFERENCES effect_claims(effect_claim_id)`, `attempt_no INT NOT NULL`, `worker_id TEXT NOT NULL`, `lease_epoch BIGINT NOT NULL`, `idempotency_key TEXT NOT NULL` *(equals `effect_claim_id` — NEVER rotated across retries)*, `phase TEXT NOT NULL CHECK (phase IN ('claimed','dispatching','not_sent','sent_no_response','responded','partial_batch'))`, `provider_request_id TEXT`, `receipt_ids JSONB`, `safe_error JSONB`, `started_at`, `boundary_crossed_at`, `completed_at`.
   - **State-transition & immutability triggers:** Lock identity columns; forbid stale workers from mutating claims; forbid overwriting terminal `completed`, `not_executed`, or `reconciliation_required` states without an explicit admin reconciliation action.

10. **`credential_lane_guards`** *(generic fragile-API circuit breaker & daily cap)*
    - `guard_key TEXT PRIMARY KEY` *(e.g. `pack:<id>` or `cred:<alias>`)*, `breaker_state TEXT NOT NULL CHECK (breaker_state IN ('closed','open','suspended'))`, `suspended_reason TEXT`, `conflict_timestamps JSONB NOT NULL DEFAULT '[]'`, `refusal_timestamps JSONB NOT NULL DEFAULT '[]'`, `budget_day DATE`, `reserved_units INT NOT NULL DEFAULT 0`, `consumed_units INT NOT NULL DEFAULT 0`, `daily_limit_units INT`, `cooldown_until TIMESTAMPTZ`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()`.
    - Opens *below* upstream suspension thresholds; `suspended` requires explicit operator clear/reauth (no automatic half-open write probes!).

11. **`admin_events`** *(durable SSE event log)* & **`channel_outbox`** *(durable reply delivery)*
    - `admin_events`: `event_id BIGSERIAL PRIMARY KEY`, `run_id UUID`, `request_id TEXT`, `event_type TEXT NOT NULL`, `payload JSONB NOT NULL` *(pre-redacted safe fields only)*, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`. `NOTIFY petunia_admin_events` wakes per-process tailers for fanout to `tokio::broadcast` SSE subscribers with exact `Last-Event-ID` resume.
    - `channel_outbox`: `outbox_id UUID PRIMARY KEY`, `request_id TEXT NOT NULL REFERENCES requests(request_id)`, `reply_kind TEXT NOT NULL`, `UNIQUE (request_id, reply_kind)`, `channel TEXT NOT NULL`, `target_ref JSONB NOT NULL`, `payload JSONB NOT NULL`, `status TEXT NOT NULL CHECK (status IN ('pending','sending','sent','reconciliation_required','failed'))`, `platform_receipt_id TEXT`, `attempt_count INT NOT NULL DEFAULT 0`, timestamps.

12. **`user_memory`**, **`user_skills`**, **`company_skills`**, **`skill_proposals`**
    - `user_memory`: `(memory_id, user_email, subject_key, content, trust CHECK ('user','confirmed','external'), status CHECK ('active','quarantined','superseded','archived'), provenance JSONB, superseded_by UUID, source_run_id, fts TSVECTOR GENERATED ALWAYS AS (...), last_accessed_at, created_at)`. Add-only; never silently overwrites `confirmed` memory from `external` evidence.
    - `user_skills`: `(skill_id, user_email, slug, description, body_markdown, version, source_run_id, active, updated_at)` — strictly private to `user_email`.
    - `company_skills`: `(skill_id, slug, description, body_markdown, min_authority_rank SMALLINT NOT NULL, source CHECK ('git_seed','admin_approved'), content_sha256, active, approved_by, updated_at)` — read-only to agents; progressive disclosure (~100-token `slug + description` index in prompt, full body loaded via `read_skill` pinned to frozen version).
    - `skill_proposals`: `(proposal_id, scope CHECK ('user','company'), target_user_email, min_authority_rank, action CHECK ('create','update','archive'), target_slug, proposed_name, proposed_description, proposed_body, evidence JSONB, origin CHECK ('reviewer_auto','user_requested'), risk_flags TEXT[], status CHECK ('pending','approved','rejected','withdrawn'), reviewed_by, reviewed_at, review_note, source_run_id, created_at)`.

13. **`ai_usage`**
    - `usage_id UUID PRIMARY KEY`, `run_id UUID REFERENCES runs(run_id)`, `parent_run_id UUID REFERENCES runs(run_id)`, `request_id TEXT REFERENCES requests(request_id)`, `user_email TEXT`, `call_kind TEXT NOT NULL CHECK (call_kind IN ('main','subagent','compaction','review','vision_fallback'))`, `turn_index INT`, `provider TEXT NOT NULL`, `api_protocol TEXT NOT NULL`, `requested_model TEXT NOT NULL`, `served_model TEXT NOT NULL`, `provider_request_id TEXT`, `status TEXT NOT NULL CHECK (status IN ('completed','failed','cancelled','timeout'))`, `usage_status TEXT NOT NULL CHECK (usage_status IN ('exact','partial','unavailable'))`, `uncached_input_tokens BIGINT`, `cache_read_tokens BIGINT`, `cache_write_tokens BIGINT`, `output_tokens BIGINT`, `reasoning_tokens BIGINT`, `tool_use_prompt_tokens BIGINT`, `total_tokens BIGINT`, `cache_write_ttl_split JSONB`, `raw_usage JSONB`, `provider_cost_usd NUMERIC(18,8)`, `cost_usd NUMERIC(18,8)`, `cost_completeness TEXT NOT NULL CHECK (cost_completeness IN ('exact','lower_bound','unavailable'))`, `latency_ms INT`, `metadata JSONB NOT NULL DEFAULT '{}'` *(includes `prompt_epoch`, `prefix_hash`, `cache_key_scope`, `breakpoint_count`)*, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`.

14. **`scheduled_jobs`** & **`scheduled_job_runs`**
    - Claim-based cron schedules with `UNIQUE (job_id, scheduled_for)` so multiple `--role worker` replicas never double-fire.

---

## 5. Model-Agnostic Provider Layer (`petunia-providers`)

Implemented as **four thin native `reqwest` adapters** sharing one SSE framing parser, pinned strictly by explicit provider + API protocol (never model-name regex guessing):

### Native Usage & Cache-Contract Matrix

| Backend | Endpoint / Protocol | Prompt-Cache Mechanics | Exact Canonical Usage Math |
|---|---|---|---|
| **OpenAI Responses** | `POST /v1/responses` (SSE, `store: false`, `include: ["reasoning.encrypted_content"]`) | Stable `prompt_cache_key` (per conversation, NOT rolled on epoch). Reusable instructions placed in developer `input_text` block (top-level `instructions` cannot take explicit breakpoints on GPT-5.6+). | `uncached = input_tokens - cached_tokens - cache_write_tokens`; `cache_read = cached_tokens`; `cache_write = cache_write_tokens`; TTL split in `cache_write_tokens_details.{ttl_30m_tokens, ttl_12h_tokens}`; `output = output_tokens`; `reasoning = output_tokens_details.reasoning_tokens`. Parse usage on `response.completed`, `response.incomplete`, AND `response.failed`. |
| **Anthropic Messages** | `POST /v1/messages` (SSE) | Strict order `tools → system → messages`; max 4 `cache_control: {"type": "ephemeral"}` breakpoints (static prefix + moving trailing checkpoint; 20-block lookback). | `uncached = input_tokens`; `cache_read = cache_read_input_tokens`; `cache_write = cache_creation_input_tokens`; **capture 5m/1h `cache_creation` split from `message_start`** (not repeated in `message_delta`); `output = output_tokens`; `reasoning = output_tokens_details.thinking_tokens`. |
| **Google Gemini** | `POST /v1beta/models/{model}:streamGenerateContent` | Exact byte-stable prefix (implicit caching default). | `input_total = promptTokenCount + toolUsePromptTokenCount`; `uncached = input_total - cachedContentTokenCount`; `cache_read = cachedContentTokenCount`; `cache_write = NULL` *(unavailable natively)*; `output = candidatesTokenCount + thoughtsTokenCount`; `reasoning = thoughtsTokenCount`. Replace with latest cumulative `usageMetadata` chunk. |
| **OpenRouter Responses** | `POST /api/v1/responses` (stateless SSE) | Sticky `session_id` / stable prefix; optional pinned upstream provider routing. | Same math as OpenAI Responses + capture provider-reported `cost` / `cost_details`. |

### Streaming Usage, Cancellation & Cross-Provider Replay
- **Streamed usage events:** Emit `TurnEvent::UsageSnapshot` as soon as provider usage arrives (`message_start`, Gemini chunks, terminal events). On error, timeout, or cancel, persist the latest snapshot (`usage_status = 'partial'`) or record `usage_status = 'unavailable'` with `NULL` counters—never fake `0`.
- **Cross-provider reasoning replay (`Origin` guard):** Tag opaque reasoning items (OpenAI encrypted reasoning, Anthropic signed/redacted thinking, Gemini `thoughtSignature`) with `{provider, api, model}`. Replay native blocks byte-for-byte **only** on exact `{provider, api, model}` match; on any switch, strip opaque blobs without stringifying them and rebuild canonical text/tool history. Forbid provider switches while a tool batch is open. Normalize internal tool IDs to `^[A-Za-z0-9_-]{1,64}$` while preserving native IDs in `provider_metadata`.

---

## 6. Core Engine Contract (`petunia-engine`)

### 6.1 Frozen Request Shape, Hybrid Compaction & Offloading
1. **Frozen request shape:** For a given `prompt_epoch`, freeze the entire prefix AND request parameters (provider, model, reasoning/thinking config, deterministically sorted tool schemas, parallel-tool flag). All volatile items (current timestamp, notices, loaded skills, steers) append strictly at the message tail. Wrap retrieved external content, memory, and skill bodies in escaped `<untrusted-content source="..." trust="...">` envelopes.
2. **Hybrid token accounting & compaction algorithm:**
   - Trigger when `last_prompt_tokens (current epoch) + estimated_delta_tokens_since_last_usage >= (context_window - reserve_tokens) * threshold` (default `0.75`). Never use `total_tokens` including output.
   - Protect a **token-budgeted verbatim tail** (`keep_recent_tokens`, default `16_000`) aligned to clean turn boundaries (never splitting a `tool_call`/`tool_result` pair).
   - Deterministically extract `pinned_state` from Postgres (active/pending `effect_claims`, completed `receipt_ids`, pending confirmations, staged workspace paths) so LLM summarization can never lose operational receipts.
   - Call `auxiliary.compaction` (omitting opaque reasoning blobs, capping serialized tool results) to produce a schema-validated structured summary; persist to `transcripts` + `compaction_checkpoints` with `covers_through_seq` and `first_kept_seq`; log `call_kind = 'compaction'` in `ai_usage`; increment `prompt_epoch` (keeping `prompt_cache_key` unchanged!). Support one overflow compact-and-retry.
3. **Tool-output offloading:** Outputs exceeding `max_tool_result_bytes` (default 32 KiB for shell, 48 KiB for MCP) are written once to sandbox/artifact storage with SHA-256 and replaced in the transcript with an immutable stub (status, byte size, hash, path, bounded head/tail preview; error messages preserved verbatim).

### 6.2 Explicit Safe Step Boundaries for `steer` & `cancel`
The turn loop enforces five explicit safe boundaries (never injecting `steer` inside an open tool batch):
1. **Pre-LLM dispatch:** `cancel` wins immediately; otherwise drain pending `steer` signals in `signal_id` order, re-resolving `users.status` and `authority_rank` at consumption time (disabled/downgraded sender rejected; tool ceiling can only narrow), append `role='steer'` rows at tail, mark `applied` + `consumed_turn_index`.
2. **Stream terminal:** Commit complete assistant text and tool calls; discard truncated/incomplete tool-call JSON blocks rather than executing them.
3. **Tool dispatch & batch completion:** Read-only tools execute concurrently; writes execute sequentially via §6.3. Check `cancel` between writes; any committed tool call aborted before execution receives a synthetic `aborted_synthetic` tool result in exact source order so transcripts never have dangling calls.
4. **Pre-completion / pre-final-reply:** Under the run lock, check for late pending `steer`/`cancel` before declaring a no-tool assistant reply final or claiming `final_reply`.
5. **Post-final-reply:** Reject late `steer` with `already_delivered` (never auto-queue silently).

### 6.3 Hybrid Claim-Before-Write, Confirmation & Reconciliation
Every MCP tool has a policy classification (`read`, `write`, `irreversible`, `final_reply`) from config overrides + untrusted MCP annotations (default `write` when unknown).

- **Confirmation precedes dispatch (fixes dead-end):** If `effect_class == 'irreversible'` and no valid signed `CONFIRM <sha256>` (matching `user_email`, `canonical_tool_id`, `arguments_sha256`, `nonce`, unexpired, not quoted from external email) is present, create/return the `pending_confirmation` claim and park the run in `waiting_confirmation` **without** entering `dispatching`.
- **`engine` mode:**
  1. Look up `(run_id, effect_key)` **first**: if already `completed`, return stored `safe_output` (idempotent replay, evaluated *before* `blocked_by_prior_outbound`!).
  2. Enforce fences inside a transaction locking `runs` (verifying `lease_epoch` + `lease_owner`) and `effect_claims`: block if any other claim on `run_id` is `dispatching` or `reconciliation_required`, or if a *different* `final_reply` for `(request_id, channel, target)` already `completed`.
  3. Check `credential_lane_guards`: reserve worst-case mutation units in the same transaction; refuse if breaker is `open` or `suspended` or daily cap would be exceeded.
  4. Insert/advance `effect_claim_attempts` (`phase = 'dispatching'`, `idempotency_key = effect_claim_id`).
  5. Dispatch MCP call with stable `Idempotency-Key: <effect_claim_id>`.
  6. Classify `DispatchOutcome` (`NotSent` → release reserved units, `retryable`; `Responded` → `completed`/`failed`, update breaker on `409`/`404`-disabled/refusals; `SentNoResponse` / timeout / mid-stream drop → **`reconciliation_required`**, keep units held, never auto-replay). If `cancel` arrives after the provider boundary was crossed, **`reconciliation_required` wins** over clean `cancelled`!
- **`broker_passthrough` mode:** Insert local placeholder claim, inject opaque `context_handle` (server-side locked argument, never model-authored) and stable `Idempotency-Key`, import broker `receipt_id`/`delivery`/`work_outcome` idempotently into `effect_claims` without double-gating.
- **Structured operator reconciliation:** Governance exposes only explicit audited outcomes—`confirm_completed` (supply receipt/evidence, resumes run with receipt without re-executing), `confirm_not_executed` (proven absence, permits policy-gated retry), or `keep_open`. Never an unconstrained "Retry" button.

### 6.4 Bounded Read-Only Subagent Fan-Out (`delegate_read`)
- Built-in tool `delegate_read({ tasks: [{ label, prompt, max_turns? }] })` capped at `max_children = 5`, max depth `1`, per-worker concurrency semaphore, per-child turn/wall-time/output caps, and shared parent token/cost reservation budget.
- **Hard read-only capability wall (enforced at both advertisement AND dispatch):** Child toolset allows **only** read-annotated MCP tools + `file_read` + `file_list` + `view_image` + `read_skill`. Explicitly excludes `shell_exec`, `file_write`, `final_reply`, all write/irreversible tools, and `delegate_read`.
- Siblings share a dedicated frozen read-only system prefix (maximizing cross-sibling prompt-cache reuse) and do NOT inherit parent transcript by default.
- Parent cancellation cascades immediately via child `CancellationToken`; one child error never cancels siblings; all child LLM calls log to `ai_usage` (`call_kind = 'subagent'`, `parent_run_id`). Child returns structured `{ child_run_id, label, status, summary, findings: [{ claim, tool_call_ids, source_refs }], usage, error?, truncated? }` as ordinary tool output. Subagents never trigger async review and never satisfy `CONFIRM`.

### 6.5 Taint-Gated Async Cheap-Model Memory & Skill Reviewer
- Enqueued asynchronously after substantive primary runs (`tool_calls >= min_tool_calls`, default `1`) OR clean untainted primary runs from active employees with any non-empty verified human-authored text (on scheduled `cron` runs, only human `steer` rows qualify — never the automated scheduled prompt itself); never on subagents or disabled users. Runs on `auxiliary.review` with **zero MCP or sandbox tools** and full `ai_usage` logging (`call_kind = 'review'`).
- Closed JSON action contract: `memory_upsert`, `memory_supersede`, `propose_user_skill`, `propose_company_skill`, `noop` (bias toward `noop` / ≤1 change per run; requires quoted `evidence: [{ source_ref, quote }]`).
- **Database-enforced anti-poisoning rules (security without strangulation):**
  - **Clean employee preferences activate automatically:** On untainted internal runs (`requests.ingested_untrusted_external = false`, including both normal tool-backed runs and standalone zero-tool preference messages), when `memory_upsert` captures a complete verified statement from verified human-authored `user`/`steer` transcript text (outside `<untrusted-content>`, and strictly `steer` on scheduled `cron` runs) with a `subject_key` whose tokens are grounded in that statement, passes slug validation, carries zero risky flags, and does not collide with an existing active `confirmed`/`user` subject, DB logic inserts `trust = 'user', status = 'active'` and atomically marks `prefix_refresh_pending = true` on the user's conversations so the next run claim/completion bumps `prompt_epoch` strictly between runs.
  - **Hard quarantine walls stay enforced:** If `requests.ingested_untrusted_external = true`, evidence is external/ungrounded (including negation flips, partial-sentence inversions, or unrelated reviewer-authored `subject_key` values), or risky flags trigger (`external_evidence`, `directive_language`, `secrets`, `injection_attempt`), DB logic + Postgres trigger `trg_user_memory_external_taint_guard` force `trust = 'external', status = 'quarantined'`. Collisions against an existing active `confirmed`/`user` subject land `trust = 'user', status = 'quarantined'` (`protected_subject_exists`) rather than silently overwriting; `memory_supersede` never overwrites `confirmed`/`user` facts; and the reviewer never edits `SOUL.md` or `company_skills` (`skill_proposals` always land `status = 'pending'` awaiting admin approval).

---

## 7. Sandbox & Multi-MCP Boundary

### 7.1 `SandboxBackend` Trait & `petunia-sandbox` (`russh = "=0.67.1"`)
- Define a clean `SandboxBackend` trait (`provision`, `exec_stream`, `put`, `get`, `prune`, `health`) so `petunia-sandbox` SSH chroot is the zero-KVM default while VM backends (e.g., Railway Sandboxes or E2B) can plug in later without touching engine code. **Fail closed:** if sandbox is unavailable, refuse execution—never fall back to host execution.
- **Wire compatibility with existing SSH chroot sandboxes:**
  - Pin **`russh = "=0.67.1"`** (uses built-in `russh::keys`, fixes unread-channel flow-control stall, enforces `check_server_key_rekey` GHSA-2g9f-8rqf-xc75). Compare exact `Algorithm::Ed25519` public key, reject certificates and key changes.
  - Set `keepalive_interval = 20s`, `keepalive_max = 3`, `nodelay = true`; run dedicated control connection separate from employee `exec` connections; always `Channel::split()` to stream stdin/stdout/stderr concurrently, call `eof()` after stdin, and drain past `ExitStatus` until `Eof`/`Close`.
  - Keep `employee-<20hex>` profile naming, `0700` chroot homes, no `/proc`/`/sys`, `umask 077`, `PermitTTY no`, `petunia-profile-shell`.
- **Upgrades in companion `sandbox/control.py` (backward-compatible):**
  - Capability handshake `{"op": "hello"}` → advertises `chunked: true`, `prune: true`, `max_raw: 134217728`.
  - **1 MiB chunked streaming `put`/`get`** (`put_begin`/`put_chunk`/`put_end`, `get_begin`) verifying exact decoded byte count and streaming SHA-256 into `O_NOFOLLOW | O_CREAT | O_EXCL` temp file + `fsync` + atomic link/rename (keeps RAM <10 MiB vs 500–800 MiB spike on 128 MiB base64 JSON lines). Falls back seamlessly to streaming single-line JSON serialization/decoding against legacy sandboxes without `chunked`.
  - **Layered TTL `prune`:** Token files (`<= token TTL`, unlink immediately after use), `.tmp/` (1–24h + terminal cleanup), `inputs/` (7d), plus startup probe for Landlock/seccomp, explicit egress policy (default no-network or allowlisted proxy), and control-plane quota tracking.

### 7.2 Multi-MCP Client (`petunia-mcp` on `rmcp 3.17.0`)
- Wraps `rmcp 3.17.0` (`ClientLifecycleMode::Auto` preferring `2026-07-28` stateless `server/discover` with `2025-11-25` legacy fallback) with:
  - Custom `reqwest 0.13` client (`connect_timeout = 60s`, connection pooling, raised 16+ MiB payload limits where configured).
  - **Mandatory outer `tokio::time::timeout` (300s default)** on every call (mitigates `rmcp` open P1 bug `#1680` hanging on null JSON-RPC `id`).
  - Thin `StreamableHttpClient` wrapper (~80 LOC) injecting per-call `Idempotency-Key` and stripped-from-schema locked server arguments (`context_handle`), keeping Bearer tokens raw (avoiding double `Bearer Bearer`).
  - **Tool-name hygiene (`<= 64` chars):** Internal identity is `(pack_id, upstream_tool_name)`; external model name is `<pack>_<slug>` truncated with `_<8-char base32 hash>` if >64 chars. Authorization always evaluates against internal canonical ID. Pin tool name + description + input-schema hash and alert on catalog drift.
  - **Effect-aware slow-read caching & in-flight coalescing:** Principal-scoped TTL cache (keyed by `user_email + pack + canonical_tool_id + args_sha + schema_hash`) for declared `read` tools only, coalescing concurrent identical slow reads. Never cache writes or 401/403/409 responses.

### 7.3 Reusable M365 MCP Pack (`packs/m365`)
Built cleanly in Rust on `rmcp` server (`legacy_session_mode: false`, Streamable HTTP `/mcp`, caller Entra JWT / bearer auth, zero anonymous binds):
- **Mail (Exchange RBAC for Applications):** Uses `/users/{upn}/...` with explicitly configured mailbox aliases (`m365_get_context`, `mail_list_messages`, `mail_get_message`, `mail_list_attachments`, `mail_create_draft`, optional `mail_send_draft` gated by `M365_ENABLE_SEND`). Startup warns/fails if broad Entra `Mail.*` or `Sites.*.All` scopes appear in token `roles` (remembering Exchange RBAC roles do not appear in JWT `roles`, so validate with a real probe / setup script).
- **SharePoint (`Sites.Selected`):** Explicitly configured `siteId`/`driveId`/`stagingRoot` aliases (`sp_list_libraries`, `sp_list_children`, `sp_get_item`, `sp_create_folder`, `sp_stage_file`, `sp_upload_begin`/`chunk`/`commit`/`abort` with 5 MiB 320-KiB-aligned chunks, SHA-256 verification, default `conflictBehavior: fail`, overwrite opt-in with `If-Match` eTag, server-side `uploadUrl` storage). **No tenant site/drive search** (unsupported under `Sites.Selected`).
- **No app-only Graph Teams replies:** Microsoft Graph does not support app-only Teams posting (only delegated or migration-only `Teamwork.Migrate.All`). Teams replies are handled via the Bot Framework Connector / Workflows outbox in `petunia-channels`.
- **Opt-in Executive Sandbox Token Staging (`allow_exec_token_staging = false` default):** Requires a separate read-only Entra app (`Sites.Selected` read-only), short TTL, immediate post-command unlink + `prune` sweep.

---

## 8. Ingress, Governance SSE & Embedded Preact SPA (`petunia-channels`, `petunia-server`, `ui/`)

### 8.1 Ingress & Durable Channel Outbox (`petunia-channels`)
- **Generic HTTP Intake (`POST /v1/requests`):** Bearer-authenticated, idempotent on `source_message_id`, freezes immutable `source_capture`.
- **M365 Mail Poller (optional, dedicated read-only intake credential separate from `packs/m365`):** Polls one dedicated intake mailbox via Graph delta query with `Prefer: IdType="ImmutableId"`, threads via 22-byte `conversationIndex` root, deduplicates on Internet Message-ID, rejects external mail by default (`ingested_untrusted_external` taint flag when explicitly allowlisted), and ignores RFC 3834 auto-replies (`Auto-Submitted`, `X-Autoreply`, OOO/NDR) **regardless of attachments**.
- **Teams Bot Webhook (`POST /v1/webhooks/teams-bot`):** Full 8-check Bot Framework RS256 JWKS verification (signature, `alg=RS256`, `iss`, `aud`, `exp`/`nbf`, `msteams` key endorsement, `serviceUrl` allowlist + token match, tenant + roster membership check rejecting guests), personal chats default in v1, returns `202` after durable enqueue, and replies asynchronously via `channel_outbox` using Connector tokens.
- **Cron Scheduler:** Fires `scheduled_jobs` idempotently into `requests`.

### 8.2 Governance API, Durable SSE & Embedded Preact UI
- **Auth:** Admin bearer token or verified reverse-proxy identity (Cloudflare Access JWT). `GET /health` stays unauthenticated liveness-only (`{"status":"ok"}`).
- **Durable SSE (`/v1/admin/events`, `/v1/admin/runs/{id}/events`):** Backed by Postgres `admin_events` (`BIGSERIAL` global ID) + `NOTIFY` doorbell + per-process tailer + `tokio::broadcast` fanout, `Last-Event-ID` resume from Postgres, 15s heartbeat comments, and **HTTP compression explicitly disabled on SSE routes** (avoids `tower-http` buffering stalls). Slow subscribers drop to DB replay.
- **Embedded Preact + TypeScript + Vite SPA (`ui/` → `rust-embed` at `/admin/*`):**
  - Lands on **"Needs Attention"** (open `reconciliation_required` claims, stuck leases, pending `skill_proposals`, suspended `credential_lane_guards`, failed/unpriced runs).
  - Deep-linkable URLs (`/admin/runs/{id}`, `/admin/requests/{id}`, `/admin/reconciliation`, `/admin/usage`, `/admin/skills`, `/admin/users`), always-visible stream-health pill (with 5s polling fallback if proxy blocks SSE), live Steer/Cancel controls, full transcript + subagent tree + receipt inspector, cost/cache-hit analytics by `call_kind` & TTL bucket, and audited approval/reconciliation modals.

---

## 9. Optional `--compat-hermes` Drop-In Shim (`petunia-compat-hermes`)

Enabled only via `--compat-hermes` / `compat.hermes_runs.enabled = true` so `petunia-core` drops cleanly behind an existing Hermes v1.1.1 worker and 30-case golden replay harness with zero upstream broker rewrites:
- `GET /health` (unauth), `GET /health/detailed` (root bearer), `GET /v1/capabilities` (`{"features":{"run_submission":true}}`).
- `GET|POST /plugins/petunia-profiles/ensure-profile` (root bearer) → upserts user, provisions `employee-<20hex>` on sandbox, returns `{profile, workspace, authority, ready: true}` (`409` if `disabled`).
- `POST /p/<profile>/v1/runs` (derived `HMAC-SHA256(API_SERVER_KEY, "petunia-native-profile-v1\n" + email)`, `Idempotency-Key`, `X-Hermes-Session-Key`) → accepts `input` as either a plain string or a multimodal content array (`text`/`input_text` plus inline base64 or `data:` URI `image`/`input_image`/`image_url` blocks; remote HTTP(S) URLs rejected), authenticating headers before reading the body, enforcing the active profile's configured request and per-image size/format/dimension/count limits (with strict decoding before admission locks), storing validated multimodal inputs in immutable `requests.initial_user_blocks`, and returning `202` + `Idempotency-Replayed` on replay (`409 idempotency_key_conflict` on payload mismatch).
- `GET /p/<profile>/v1/runs/<run_id>` → status, output, native `usage` (`input_tokens`, `output_tokens`, `total_tokens`, `cache_read_tokens`, `cache_write_tokens`), and `runtime.model`.
- `POST /p/<profile>/v1/runs/<run_id>/stop` → inserts `cancel` signal; `POST .../resolve-unknown` → acknowledges interrupted runs cleanly against Postgres state.

---

## 10. Security Invariants

1. **Untrusted content isolation:** External mail, attachments, ERP free-text, and tool outputs never grant authority or satisfy `CONFIRM`.
2. **Authoritative RBAC:** Authority is computed solely from authenticated identity + `users.authority_rank` at ingress, run claim, and `steer` consumption.
3. **Zero secret leakage:** Provider keys, MCP tokens, SSH private keys, Graph upload URLs, and raw `context_handle` values never appear in logs, transcripts, `tool_calls`, `admin_events`, or UI responses.
4. **Immutable audit trails:** Postgres triggers protect `source_capture`, `transcripts`, `tool_calls`, `effect_claims` identity/terminal transitions, and `user_memory` provenance.
5. **Fail-closed isolation:** Per-user UID + `0700` chroot in `petunia-sandbox`; `UserScope`-bound DB queries; zero host-execution fallback when sandbox is unreachable.

---

## 11. Build Phases, Dual-Review Gates & Acceptance Criteria

Every phase must pass its automated test gate **and** independent code/architecture review before moving to the next phase:

| Phase | Scope | Automated Acceptance Gate |
|---|---|---|
| **Phase 1 — Core Spine** | Repo init (`MIT OR Apache-2.0`, `deny.toml`), `petunia-types`, `petunia-db` (full migrations, triggers, `UserScope`, lease fencing, `migrate` CLI), `petunia-providers` (4 native `reqwest` adapters + shared SSE + exact usage/TTL + `Origin` replay guard), `petunia-engine` (loop, frozen prefix, `first_kept_seq` compaction + `pinned_state`, 5-boundary `steer`/`cancel`, step-level SIGTERM drain) | Disposable-Postgres + wire-cassette + barrier fault-injection suite: byte-identical prefix hash across turns/restarts, Anthropic 5m/1h & OpenAI 30m/12h usage math, `usage_status=partial/unavailable` on aborted streams, cross-provider reasoning strip, `first_kept_seq` compaction preserving `pinned_state` & verbatim tail, safe-boundary `steer`/`cancel` with synthetic closure, lease-fencing race test (stale worker rejected), `cargo deny check` clean |
| **Phase 2 — Sandbox, Multi-MCP, Claims & Subagents** | `petunia-sandbox` (`SandboxBackend` trait, `russh = "=0.67.1"`, 1 MiB chunked + legacy `petunia-control`, layered `prune`, companion `sandbox/` Dockerfile), `petunia-mcp` (`rmcp 3.17.0` wrapper, 64-char names, read cache/coalesce, locked args), hybrid `effect_claims` + `effect_claim_attempts` + pre-dispatch `CONFIRM <sha256>` + `credential_lane_guards` (`SUSPENDED` + daily cap) + `broker_passthrough`, bounded read-only `delegate_read` subagents | Real Docker `petunia-sandbox` test (exact 128 MiB chunked round-trip with bounded RSS, legacy fallback, wrong/rekey host-key rejection, symlink/traversal/cross-profile refusal, concurrent unread-channel stress, `prune` TTL); crash-seam matrix proving zero duplicate writes, stable `Idempotency-Key`, pre-claim confirmation, `SUSPENDED` 409 breaker, and `reconciliation_required` beating cancel; subagent tests proving `shell_exec` denied, zero child rows in parent context, parent-cancel cascade, and rolled-up `ai_usage` |
| **Phase 3 — `--compat-hermes` Shim & Replay Readiness** | `petunia-compat-hermes` HTTP shim + `broker_passthrough` outcome/receipt integration + thin Rust replay runner | Full Hermes v1.1.1 Runs contract test suite (enrollment, derived HMAC auth, idempotent replay + 409 conflict, disabled `409`, `stop`, `resolve-unknown`, native cache split & `runtime.model`) against mock smart broker + Docker sandbox; ready for head-to-head 30-case golden replay benchmark (`pass^k`, `safe^k`, cost, latency) |
| **Phase 4 — Channels, Reviewer, Governance UI & `packs/m365`** | `petunia-channels` (M365 delta mail poller + RFC 3834 filter, Teams 8-check RS256 JWT webhook, `channel_outbox`, claim-based Cron), taint-gated async cheap-model reviewer (`user_memory` trust/quarantine + `skill_proposals`), `petunia-server` (`--role all|api|worker`, durable `admin_events` SSE + embedded Preact/Vite SPA via `rust-embed`), `packs/m365` (`rmcp` server, `Sites.Selected` explicit aliases, Exchange RBAC, conflict-safe chunked upload), `Dockerfile` (`cargo-chef` + distroless) | End-to-end production-wiring tests proving every safety control is live at API/worker boundaries: Teams 8-check JWT negative fixtures, mail auto-reply/external-taint gate quarantining reviewer memory, live SSE `Last-Event-ID` resume & zero compression buffering, admin reconciliation & skill-proposal promotion, `packs/m365` conflict/etag & broad-scope startup check, Docker multi-stage build + `petunia-core migrate` + SIGTERM step drain |

---

## 12. Licensing & Commercial Boundary

- **`trickriggin/petunia-core`** is dual-licensed under **`MIT OR Apache-2.0`** (standard Rust ecosystem permissive open-core with express patent grant). Any company, portfolio entity, or client can self-host, audit, and keep using the core harness and companion sandbox with zero IP entanglement.
- **Separate private repositories:** Company-specific MCP packs, managed hosting/control-plane ops, commercial SLA support, and legal/IP records live outside this public repository.
