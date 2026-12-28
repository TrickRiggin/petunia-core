-- SPDX-License-Identifier: MIT OR Apache-2.0
-- petunia-core initial schema (v1.1)

-- 1. Users
CREATE TABLE users (
    email TEXT PRIMARY KEY,
    display_name TEXT,
    authority TEXT NOT NULL CHECK (authority IN ('employee', 'executive', 'admin')),
    authority_rank SMALLINT NOT NULL CHECK (authority_rank IN (10, 20, 30)),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'disabled')),
    sandbox_profile TEXT UNIQUE NOT NULL,
    sandbox_ssh_private_key_enc BYTEA,
    sandbox_ssh_public_key TEXT,
    soul_markdown TEXT,
    preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT users_authority_rank_match CHECK (
        (authority = 'employee' AND authority_rank = 10)
        OR (authority = 'executive' AND authority_rank = 20)
        OR (authority = 'admin' AND authority_rank = 30)
    )
);

-- 2. Conversations
CREATE TABLE conversations (
    conversation_id UUID PRIMARY KEY,
    channel TEXT NOT NULL,
    external_key TEXT NOT NULL,
    user_email TEXT NOT NULL REFERENCES users(email),
    prompt_epoch BIGINT NOT NULL DEFAULT 1,
    frozen_system_hash TEXT,
    frozen_request_shape JSONB,
    frozen_tool_contract_hash TEXT,
    frozen_memory_snapshot TEXT,
    frozen_skills_index JSONB,
    last_prompt_tokens BIGINT,
    last_usage_epoch BIGINT,
    last_usage_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT conversations_unique_key UNIQUE (channel, external_key, user_email)
);
CREATE INDEX idx_conversations_user ON conversations (user_email, updated_at DESC);

-- 3. Requests
CREATE TABLE requests (
    request_id TEXT PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(conversation_id),
    channel TEXT NOT NULL,
    source_message_id TEXT UNIQUE NOT NULL,
    user_email TEXT NOT NULL REFERENCES users(email),
    authority_snapshot TEXT NOT NULL CHECK (authority_snapshot IN ('employee', 'executive', 'admin')),
    subject TEXT,
    initial_user_message TEXT NOT NULL DEFAULT '',
    source_capture JSONB NOT NULL,
    source_capture_sha256 TEXT NOT NULL,
    ingested_untrusted_external BOOLEAN NOT NULL DEFAULT false,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN (
        'queued', 'running', 'completed', 'partial', 'blocked',
        'failed', 'cancelled', 'waiting_confirmation',
        'reconciliation_required', 'unauthorized', 'ignored'
    )),
    blocked_reason TEXT,
    work_outcome JSONB,
    delivery_receipt JSONB,
    continuation_of TEXT REFERENCES requests(request_id),
    superseded_by TEXT REFERENCES requests(request_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_requests_user_created ON requests (user_email, created_at DESC);
CREATE INDEX idx_requests_status ON requests (status, created_at DESC);

-- 4. Runs
CREATE TABLE runs (
    run_id UUID PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES requests(request_id),
    conversation_id UUID NOT NULL REFERENCES conversations(conversation_id),
    parent_run_id UUID REFERENCES runs(run_id),
    run_kind TEXT NOT NULL CHECK (run_kind IN ('primary', 'subagent')),
    user_email TEXT NOT NULL REFERENCES users(email),
    authority TEXT NOT NULL CHECK (authority IN ('employee', 'executive', 'admin')),
    authority_rank SMALLINT NOT NULL CHECK (authority_rank IN (10, 20, 30)),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN (
        'queued', 'running', 'completed', 'failed', 'cancelled',
        'waiting_confirmation', 'reconciliation_required'
    )),
    priority INT NOT NULL DEFAULT 0,
    opaque_context_handle_sha256 TEXT UNIQUE,
    opaque_context_expires_at TIMESTAMPTZ,
    lease_owner TEXT,
    lease_epoch BIGINT NOT NULL DEFAULT 0,
    lease_expires_at TIMESTAMPTZ,
    turn_count INT NOT NULL DEFAULT 0,
    attempt_count INT NOT NULL DEFAULT 0,
    initial_message_materialized BOOLEAN NOT NULL DEFAULT false,
    model_override TEXT,
    final_output TEXT,
    final_outcome JSONB,
    error JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT runs_authority_rank_match CHECK (
        (authority = 'employee' AND authority_rank = 10)
        OR (authority = 'executive' AND authority_rank = 20)
        OR (authority = 'admin' AND authority_rank = 30)
    )
);
CREATE UNIQUE INDEX idx_runs_one_active_primary_per_user
    ON runs (user_email)
    WHERE status = 'running' AND run_kind = 'primary';
CREATE INDEX idx_runs_claimable
    ON runs (priority DESC, created_at ASC, run_id ASC)
    WHERE status = 'queued' AND run_kind = 'primary';
CREATE INDEX idx_runs_active_lease
    ON runs (lease_expires_at)
    WHERE status = 'running';
CREATE INDEX idx_runs_parent ON runs (parent_run_id) WHERE parent_run_id IS NOT NULL;
CREATE INDEX idx_runs_request ON runs (request_id);

-- 5. Run signals (steer / cancel)
CREATE TABLE run_signals (
    signal_id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id),
    expected_run_id UUID NOT NULL,
    idempotency_key TEXT,
    signal_type TEXT NOT NULL CHECK (signal_type IN ('steer', 'cancel')),
    sender_email TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN (
        'pending', 'applied', 'rejected_stale', 'superseded_by_cancel'
    )),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    consumed_at TIMESTAMPTZ,
    consumed_turn_index INT
);
CREATE UNIQUE INDEX idx_run_signals_idempotency
    ON run_signals (run_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX idx_run_signals_pending
    ON run_signals (run_id, signal_id ASC)
    WHERE status = 'pending';

-- 6. Transcripts (strictly append-only)
CREATE TABLE transcripts (
    seq BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(conversation_id),
    run_id UUID NOT NULL REFERENCES runs(run_id),
    run_kind TEXT NOT NULL CHECK (run_kind IN ('primary', 'subagent')),
    turn_index INT NOT NULL,
    role TEXT NOT NULL CHECK (role IN (
        'user', 'assistant', 'tool_call', 'tool_result',
        'steer', 'compaction_checkpoint', 'system_note'
    )),
    content JSONB NOT NULL,
    provider_metadata JSONB,
    token_estimate INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_transcripts_conv_seq ON transcripts (conversation_id, seq ASC);
CREATE INDEX idx_transcripts_conv_primary_seq
    ON transcripts (conversation_id, seq ASC)
    WHERE run_kind = 'primary';
CREATE INDEX idx_transcripts_run_seq ON transcripts (run_id, seq ASC);

-- 7. Compaction checkpoints
CREATE TABLE compaction_checkpoints (
    checkpoint_id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(conversation_id),
    run_id UUID NOT NULL REFERENCES runs(run_id),
    transcript_seq BIGINT NOT NULL REFERENCES transcripts(seq),
    prompt_epoch BIGINT NOT NULL,
    covers_through_seq BIGINT NOT NULL,
    first_kept_seq BIGINT NOT NULL,
    schema_version INT NOT NULL DEFAULT 1,
    summary JSONB NOT NULL,
    pinned_state JSONB NOT NULL DEFAULT '{}'::jsonb,
    tokens_before BIGINT,
    tokens_after BIGINT,
    usage_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT compaction_seq_order CHECK (first_kept_seq > covers_through_seq)
);
CREATE INDEX idx_compaction_conv_latest
    ON compaction_checkpoints (conversation_id, created_at DESC, transcript_seq DESC);

-- 8. Tool calls (strictly append-only)
CREATE TABLE tool_calls (
    tool_call_id TEXT PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id),
    turn_index INT NOT NULL,
    mcp_server TEXT,
    canonical_tool_id TEXT NOT NULL,
    external_tool_name TEXT NOT NULL,
    arguments JSONB NOT NULL,
    arguments_sha256 TEXT NOT NULL,
    effect_class TEXT NOT NULL CHECK (effect_class IN ('read', 'write', 'irreversible', 'final_reply')),
    status TEXT NOT NULL CHECK (status IN (
        'succeeded', 'failed', 'waiting_confirmation',
        'reconciliation_required', 'denied', 'aborted_synthetic'
    )),
    safe_output JSONB,
    safe_error JSONB,
    harness_offloaded_path TEXT CHECK (harness_offloaded_path IS NULL OR length(btrim(harness_offloaded_path)) > 0),
    effect_claim_id TEXT,
    duration_ms INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_tool_calls_run ON tool_calls (run_id, created_at ASC);

-- 9. Hybrid effect claims & fenced attempts
CREATE TABLE effect_claims (
    effect_claim_id TEXT PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id),
    request_id TEXT NOT NULL REFERENCES requests(request_id),
    effect_key TEXT NOT NULL,
    canonical_tool_id TEXT NOT NULL,
    arguments_sha256 TEXT NOT NULL,
    ownership_mode TEXT NOT NULL CHECK (ownership_mode IN ('engine', 'broker_passthrough')),
    is_final_reply BOOLEAN NOT NULL DEFAULT false,
    last_worker_id TEXT,
    last_lease_epoch BIGINT,
    status TEXT NOT NULL CHECK (status IN (
        'pending_confirmation', 'claimed', 'dispatching',
        'retryable', 'reconciliation_required', 'completed', 'failed', 'not_executed'
    )),
    external_receipt_id TEXT,
    provider_mutation_count INT,
    outbound_message_count INT,
    safe_output JSONB,
    safe_error JSONB,
    confirmation_challenge JSONB,
    resolution JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    reconciled_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT effect_claims_unique_run_key UNIQUE (run_id, effect_key)
);
CREATE INDEX idx_effect_claims_request_status ON effect_claims (request_id, status);
CREATE INDEX idx_effect_claims_reconciliation
    ON effect_claims (created_at ASC)
    WHERE status = 'reconciliation_required';

CREATE TABLE effect_claim_attempts (
    attempt_id BIGSERIAL PRIMARY KEY,
    effect_claim_id TEXT NOT NULL REFERENCES effect_claims(effect_claim_id),
    attempt_no INT NOT NULL CHECK (attempt_no >= 1),
    worker_id TEXT NOT NULL,
    lease_epoch BIGINT NOT NULL,
    idempotency_key TEXT NOT NULL,
    phase TEXT NOT NULL CHECK (phase IN (
        'claimed', 'dispatching', 'not_sent', 'sent_no_response', 'responded', 'partial_batch'
    )),
    provider_request_id TEXT,
    receipt_ids JSONB,
    safe_error JSONB,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    boundary_crossed_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    CONSTRAINT effect_claim_attempts_unique UNIQUE (effect_claim_id, attempt_no),
    CONSTRAINT effect_claim_attempts_idempotency_matches CHECK (idempotency_key = effect_claim_id)
);

-- 10. Durable per-credential fragile-API lane guards
CREATE TABLE credential_lane_guards (
    guard_key TEXT PRIMARY KEY,
    breaker_state TEXT NOT NULL DEFAULT 'closed' CHECK (breaker_state IN ('closed', 'open', 'suspended')),
    suspended_reason TEXT,
    conflict_timestamps JSONB NOT NULL DEFAULT '[]'::jsonb,
    refusal_timestamps JSONB NOT NULL DEFAULT '[]'::jsonb,
    budget_day DATE,
    reserved_units INT NOT NULL DEFAULT 0 CHECK (reserved_units >= 0),
    consumed_units INT NOT NULL DEFAULT 0 CHECK (consumed_units >= 0),
    daily_limit_units INT,
    cooldown_until TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 11. Durable Governance SSE events & Channel outbox
CREATE TABLE admin_events (
    event_id BIGSERIAL PRIMARY KEY,
    run_id UUID,
    request_id TEXT,
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_admin_events_run ON admin_events (run_id, event_id ASC) WHERE run_id IS NOT NULL;

CREATE TABLE channel_outbox (
    outbox_id UUID PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES requests(request_id),
    reply_kind TEXT NOT NULL,
    channel TEXT NOT NULL,
    target_ref JSONB NOT NULL,
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN (
        'pending', 'sending', 'sent', 'reconciliation_required', 'failed'
    )),
    platform_receipt_id TEXT,
    attempt_count INT NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    sent_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT channel_outbox_unique_reply UNIQUE (request_id, reply_kind)
);

-- 12. Memory & Skills (3-tier with anti-poisoning trust & progressive disclosure)
CREATE TABLE user_memory (
    memory_id UUID PRIMARY KEY,
    user_email TEXT NOT NULL REFERENCES users(email),
    subject_key TEXT NOT NULL,
    content TEXT NOT NULL,
    trust TEXT NOT NULL CHECK (trust IN ('user', 'confirmed', 'external')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'quarantined', 'superseded', 'archived')),
    provenance JSONB NOT NULL DEFAULT '{}'::jsonb,
    superseded_by UUID REFERENCES user_memory(memory_id),
    source_run_id UUID REFERENCES runs(run_id),
    fts TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(subject_key, '') || ' ' || coalesce(content, ''))
    ) STORED,
    last_accessed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT user_memory_external_never_active CHECK (trust <> 'external' OR status <> 'active')
);
CREATE INDEX idx_user_memory_user_status ON user_memory (user_email, status, created_at DESC);
CREATE INDEX idx_user_memory_fts ON user_memory USING GIN (fts);

CREATE TABLE user_skills (
    skill_id UUID PRIMARY KEY,
    user_email TEXT NOT NULL REFERENCES users(email),
    slug TEXT NOT NULL,
    description TEXT NOT NULL,
    body_markdown TEXT NOT NULL,
    version INT NOT NULL DEFAULT 1,
    source_run_id UUID REFERENCES runs(run_id),
    active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT user_skills_unique UNIQUE (user_email, slug, version)
);
CREATE INDEX idx_user_skills_active ON user_skills (user_email, slug) WHERE active = true;

CREATE TABLE company_skills (
    skill_id UUID PRIMARY KEY,
    slug TEXT NOT NULL,
    description TEXT NOT NULL,
    body_markdown TEXT NOT NULL,
    min_authority_rank SMALLINT NOT NULL CHECK (min_authority_rank IN (10, 20, 30)),
    source TEXT NOT NULL CHECK (source IN ('git_seed', 'admin_approved')),
    content_sha256 TEXT NOT NULL,
    version INT NOT NULL DEFAULT 1,
    active BOOLEAN NOT NULL DEFAULT true,
    approved_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT company_skills_unique UNIQUE (slug, version)
);
CREATE INDEX idx_company_skills_active ON company_skills (min_authority_rank, slug) WHERE active = true;

CREATE TABLE skill_proposals (
    proposal_id UUID PRIMARY KEY,
    scope TEXT NOT NULL CHECK (scope IN ('user', 'company')),
    target_user_email TEXT REFERENCES users(email),
    min_authority_rank SMALLINT NOT NULL DEFAULT 10 CHECK (min_authority_rank IN (10, 20, 30)),
    action TEXT NOT NULL CHECK (action IN ('create', 'update', 'archive')),
    target_slug TEXT NOT NULL,
    proposed_name TEXT NOT NULL,
    proposed_description TEXT NOT NULL,
    proposed_body TEXT NOT NULL,
    evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    origin TEXT NOT NULL CHECK (origin IN ('reviewer_auto', 'user_requested')),
    risk_flags TEXT[] NOT NULL DEFAULT '{}'::text[],
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'withdrawn')),
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    review_note TEXT,
    source_run_id UUID REFERENCES runs(run_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_skill_proposals_pending ON skill_proposals (created_at ASC) WHERE status = 'pending';

-- 13. AI Usage (exact per-call accounting including failures/cancels/subagents/compaction/review)
CREATE TABLE ai_usage (
    usage_id UUID PRIMARY KEY,
    run_id UUID REFERENCES runs(run_id),
    parent_run_id UUID REFERENCES runs(run_id),
    request_id TEXT REFERENCES requests(request_id),
    user_email TEXT,
    call_kind TEXT NOT NULL CHECK (call_kind IN ('main', 'subagent', 'compaction', 'review', 'vision_fallback')),
    turn_index INT,
    provider TEXT NOT NULL,
    api_protocol TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    served_model TEXT NOT NULL,
    provider_request_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('completed', 'failed', 'cancelled', 'timeout')),
    usage_status TEXT NOT NULL CHECK (usage_status IN ('exact', 'partial', 'unavailable')),
    uncached_input_tokens BIGINT,
    cache_read_tokens BIGINT,
    cache_write_tokens BIGINT,
    output_tokens BIGINT,
    reasoning_tokens BIGINT,
    tool_use_prompt_tokens BIGINT,
    total_tokens BIGINT,
    cache_write_ttl_split JSONB,
    raw_usage JSONB,
    provider_cost_usd NUMERIC(18, 8),
    cost_usd NUMERIC(18, 8),
    cost_completeness TEXT NOT NULL CHECK (cost_completeness IN ('exact', 'lower_bound', 'unavailable')),
    latency_ms INT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_ai_usage_run ON ai_usage (run_id, created_at ASC);
CREATE INDEX idx_ai_usage_parent ON ai_usage (parent_run_id) WHERE parent_run_id IS NOT NULL;
CREATE INDEX idx_ai_usage_created ON ai_usage (created_at DESC);

-- 14. Claim-based scheduled jobs
CREATE TABLE scheduled_jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    cron_expression TEXT NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'America/Los_Angeles',
    user_email TEXT NOT NULL REFERENCES users(email),
    prompt_payload JSONB NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT true,
    next_run_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE scheduled_job_runs (
    job_run_id UUID PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES scheduled_jobs(job_id),
    scheduled_for TIMESTAMPTZ NOT NULL,
    request_id TEXT REFERENCES requests(request_id),
    claimed_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT scheduled_job_runs_unique_slot UNIQUE (job_id, scheduled_for)
);

-- ============================================================================
-- IMMUTABILITY, STATE-TRANSITION & DOORBELL NOTIFY TRIGGERS
-- ============================================================================

-- Trigger 1: requests.source_capture & initial_user_message immutability
CREATE OR REPLACE FUNCTION fn_requests_source_capture_immutable() RETURNS TRIGGER AS $$
BEGIN
    IF OLD.source_capture IS DISTINCT FROM NEW.source_capture
       OR OLD.source_capture_sha256 IS DISTINCT FROM NEW.source_capture_sha256
       OR OLD.initial_user_message IS DISTINCT FROM NEW.initial_user_message
       OR OLD.ingested_untrusted_external IS DISTINCT FROM NEW.ingested_untrusted_external THEN
        RAISE EXCEPTION 'requests.source_capture, source_capture_sha256, and initial_user_message are immutable';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_requests_source_capture_immutable
BEFORE UPDATE ON requests
FOR EACH ROW EXECUTE FUNCTION fn_requests_source_capture_immutable();

-- Trigger 2 & 3: append-only transcripts and tool_calls
CREATE OR REPLACE FUNCTION fn_forbid_mutation() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'table % is strictly append-only (operation % forbidden)', TG_TABLE_NAME, TG_OP;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_transcripts_append_only
BEFORE UPDATE OR DELETE ON transcripts
FOR EACH ROW EXECUTE FUNCTION fn_forbid_mutation();

CREATE TRIGGER trg_tool_calls_append_only
BEFORE UPDATE OR DELETE ON tool_calls
FOR EACH ROW EXECUTE FUNCTION fn_forbid_mutation();

-- Trigger 4: effect_claims lease-fenced insert/update, identity lock, terminal immutability & admin reconciliation guard
CREATE OR REPLACE FUNCTION fn_effect_claims_guard() RETURNS TRIGGER AS $$
DECLARE
    res_action TEXT;
    res_operator TEXT;
    res_evidence TEXT;
    evidence_changed BOOLEAN;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'effect_claims rows cannot be deleted';
    END IF;

    IF TG_OP = 'INSERT' THEN
        IF NEW.last_worker_id IS NULL OR NEW.last_lease_epoch IS NULL THEN
            RAISE EXCEPTION 'effect_claim % insert requires non-null last_worker_id and last_lease_epoch',
                NEW.effect_claim_id;
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM runs r
            WHERE r.run_id = NEW.run_id
              AND r.request_id = NEW.request_id
              AND r.status = 'running'
              AND r.lease_owner = NEW.last_worker_id
              AND r.lease_epoch = NEW.last_lease_epoch
              AND r.lease_expires_at > clock_timestamp()
        ) THEN
            RAISE EXCEPTION 'effect_claim % insert rejected: worker (%) epoch (%) does not hold active unexpired lease on run %',
                NEW.effect_claim_id, NEW.last_worker_id, NEW.last_lease_epoch, NEW.run_id;
        END IF;
        RETURN NEW;
    END IF;

    IF OLD.effect_claim_id IS DISTINCT FROM NEW.effect_claim_id
       OR OLD.run_id IS DISTINCT FROM NEW.run_id
       OR OLD.request_id IS DISTINCT FROM NEW.request_id
       OR OLD.effect_key IS DISTINCT FROM NEW.effect_key
       OR OLD.canonical_tool_id IS DISTINCT FROM NEW.canonical_tool_id
       OR OLD.arguments_sha256 IS DISTINCT FROM NEW.arguments_sha256
       OR OLD.ownership_mode IS DISTINCT FROM NEW.ownership_mode
       OR OLD.is_final_reply IS DISTINCT FROM NEW.is_final_reply THEN
        RAISE EXCEPTION 'effect_claims identity columns are immutable';
    END IF;

    evidence_changed := (
        NEW.external_receipt_id IS DISTINCT FROM OLD.external_receipt_id
        OR NEW.provider_mutation_count IS DISTINCT FROM OLD.provider_mutation_count
        OR NEW.outbound_message_count IS DISTINCT FROM OLD.outbound_message_count
        OR NEW.safe_output IS DISTINCT FROM OLD.safe_output
        OR NEW.safe_error IS DISTINCT FROM OLD.safe_error
        OR NEW.confirmation_challenge IS DISTINCT FROM OLD.confirmation_challenge
        OR NEW.completed_at IS DISTINCT FROM OLD.completed_at
    );

    -- Terminal claims are completely immutable across all columns.
    IF OLD.status IN ('completed', 'not_executed') THEN
        IF NEW IS DISTINCT FROM OLD THEN
            RAISE EXCEPTION 'effect_claim % is terminal (%) and immutable',
                OLD.effect_claim_id, OLD.status;
        END IF;
        RETURN NEW;
    END IF;

    -- Reconciliation-parked claims: evidence and lease attribution cannot be mutated without audited active-admin resolution.
    IF OLD.status = 'reconciliation_required' THEN
        IF NEW.status = 'reconciliation_required' THEN
            IF evidence_changed
               OR NEW.reconciled_at IS DISTINCT FROM OLD.reconciled_at
               OR NEW.last_worker_id IS DISTINCT FROM OLD.last_worker_id
               OR NEW.last_lease_epoch IS DISTINCT FROM OLD.last_lease_epoch THEN
                RAISE EXCEPTION 'effect_claim % evidence cannot be modified while remaining in reconciliation_required',
                    OLD.effect_claim_id;
            END IF;
            IF NEW.resolution IS DISTINCT FROM OLD.resolution THEN
                IF NEW.resolution IS NULL OR jsonb_typeof(NEW.resolution) <> 'object' THEN
                    RAISE EXCEPTION 'effect_claim % keep_open resolution must be a JSON object', OLD.effect_claim_id;
                END IF;
                res_action := COALESCE(NEW.resolution->>'action', '');
                res_operator := lower(COALESCE(BTRIM(NEW.resolution->>'operator'), ''));
                res_evidence := COALESCE(BTRIM(NEW.resolution->>'evidence'), BTRIM(NEW.resolution->>'reason'), '');
                IF res_action <> 'keep_open' OR res_evidence = ''
                   OR NOT EXISTS (
                       SELECT 1 FROM users u
                       WHERE u.email = res_operator AND u.status = 'active' AND u.authority = 'admin'
                   ) THEN
                    RAISE EXCEPTION 'effect_claim % keep_open requires active admin operator and evidence/reason',
                        OLD.effect_claim_id;
                END IF;
            END IF;
            RETURN NEW;
        END IF;

        IF NEW.resolution IS NULL
           OR jsonb_typeof(NEW.resolution) <> 'object'
           OR NEW.reconciled_at IS NULL THEN
            RAISE EXCEPTION 'effect_claim % cannot leave reconciliation_required without audited operator resolution and reconciled_at',
                OLD.effect_claim_id;
        END IF;

        res_action := COALESCE(NEW.resolution->>'action', '');
        res_operator := lower(COALESCE(BTRIM(NEW.resolution->>'operator'), ''));
        res_evidence := COALESCE(BTRIM(NEW.resolution->>'evidence'), BTRIM(NEW.resolution->>'reason'), '');

        IF res_operator = '' OR res_evidence = '' THEN
            RAISE EXCEPTION 'effect_claim % reconciliation requires active admin operator and non-empty evidence/reason',
                OLD.effect_claim_id;
        END IF;

        IF NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = res_operator AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'effect_claim % reconciliation operator (%) must be an active admin',
                OLD.effect_claim_id, res_operator;
        END IF;

        IF NOT (
            (res_action = 'confirm_completed' AND NEW.status = 'completed')
            OR (res_action = 'confirm_not_executed' AND NEW.status = 'not_executed')
        ) THEN
            RAISE EXCEPTION 'effect_claim % invalid reconciliation action (%) for target status (%)',
                OLD.effect_claim_id, res_action, NEW.status;
        END IF;

        RETURN NEW;
    END IF;

    -- Active matching unexpired lease check FIRST (allows active worker to park into
    -- reconciliation_required with safe_output/safe_error evidence, while strictly rejecting
    -- NULL or stale worker/epoch!).
    IF NEW.last_worker_id IS NOT NULL
       AND NEW.last_lease_epoch IS NOT NULL
       AND EXISTS (
           SELECT 1 FROM runs r
           WHERE r.run_id = OLD.run_id
             AND r.status = 'running'
             AND r.lease_owner = NEW.last_worker_id
             AND r.lease_epoch = NEW.last_lease_epoch
             AND r.lease_expires_at > clock_timestamp()
       ) THEN
        RETURN NEW;
    END IF;

    -- Lease-less reaper/drain/cancel sweep fallback: ONLY `status` (dispatching ->
    -- reconciliation_required) and `updated_at` may change without an active matching lease!
    IF OLD.status = 'dispatching'
       AND NEW.status = 'reconciliation_required'
       AND NOT evidence_changed
       AND NEW.last_worker_id IS NOT DISTINCT FROM OLD.last_worker_id
       AND NEW.last_lease_epoch IS NOT DISTINCT FROM OLD.last_lease_epoch
       AND NEW.resolution IS NOT DISTINCT FROM OLD.resolution
       AND NEW.reconciled_at IS NOT DISTINCT FROM OLD.reconciled_at
       AND NEW.created_at IS NOT DISTINCT FROM OLD.created_at THEN
        RETURN NEW;
    END IF;

    RAISE EXCEPTION 'effect_claim % mutation rejected: owning run % has no matching active unexpired lease for worker (%) epoch (%)',
        OLD.effect_claim_id, OLD.run_id, COALESCE(NEW.last_worker_id, '<null>'), COALESCE(NEW.last_lease_epoch::text, '<null>');
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_effect_claims_guard
BEFORE INSERT OR UPDATE OR DELETE ON effect_claims
FOR EACH ROW EXECUTE FUNCTION fn_effect_claims_guard();

-- Trigger 4b: effect_claim_attempts lease-fenced insert/update & identity immutability guard
CREATE OR REPLACE FUNCTION fn_effect_claim_attempts_guard() RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'effect_claim_attempts rows cannot be deleted';
    END IF;

    IF TG_OP = 'UPDATE' THEN
        IF OLD.attempt_id IS DISTINCT FROM NEW.attempt_id
           OR OLD.effect_claim_id IS DISTINCT FROM NEW.effect_claim_id
           OR OLD.attempt_no IS DISTINCT FROM NEW.attempt_no
           OR OLD.worker_id IS DISTINCT FROM NEW.worker_id
           OR OLD.lease_epoch IS DISTINCT FROM NEW.lease_epoch
           OR OLD.idempotency_key IS DISTINCT FROM NEW.idempotency_key THEN
            RAISE EXCEPTION 'effect_claim_attempts identity columns are immutable';
        END IF;
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM effect_claims ec
        JOIN runs r ON r.run_id = ec.run_id
        WHERE ec.effect_claim_id = NEW.effect_claim_id
          AND r.status = 'running'
          AND r.lease_epoch = NEW.lease_epoch
          AND r.lease_owner = NEW.worker_id
          AND r.lease_expires_at > clock_timestamp()
    ) THEN
        RAISE EXCEPTION 'effect_claim_attempts % rejected: worker (%) epoch (%) does not hold active unexpired lease',
            NEW.effect_claim_id, NEW.worker_id, NEW.lease_epoch;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_effect_claim_attempts_guard
BEFORE INSERT OR UPDATE OR DELETE ON effect_claim_attempts
FOR EACH ROW EXECUTE FUNCTION fn_effect_claim_attempts_guard();

-- Trigger 5: user_memory anti-poisoning / add-only provenance guard
CREATE OR REPLACE FUNCTION fn_user_memory_trust_guard() RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'user_memory rows cannot be deleted; supersede or archive instead';
    END IF;

    IF OLD.memory_id IS DISTINCT FROM NEW.memory_id
       OR OLD.user_email IS DISTINCT FROM NEW.user_email
       OR OLD.subject_key IS DISTINCT FROM NEW.subject_key
       OR OLD.content IS DISTINCT FROM NEW.content
       OR OLD.trust IS DISTINCT FROM NEW.trust
       OR OLD.provenance IS DISTINCT FROM NEW.provenance
       OR OLD.source_run_id IS DISTINCT FROM NEW.source_run_id THEN
        RAISE EXCEPTION 'user_memory identity, content, trust, and provenance are immutable; insert a superseding row instead';
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_user_memory_trust_guard
BEFORE UPDATE OR DELETE ON user_memory
FOR EACH ROW EXECUTE FUNCTION fn_user_memory_trust_guard();

-- Doorbell NOTIFY triggers (lightweight IDs only, <8000 bytes)
CREATE OR REPLACE FUNCTION fn_notify_runs() RETURNS TRIGGER AS $$
BEGIN
    IF NEW.status = 'queued' AND (TG_OP = 'INSERT' OR OLD.status IS DISTINCT FROM 'queued') THEN
        PERFORM pg_notify('petunia_runs', NEW.run_id::text);
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_notify_runs
AFTER INSERT OR UPDATE OF status ON runs
FOR EACH ROW EXECUTE FUNCTION fn_notify_runs();

CREATE OR REPLACE FUNCTION fn_notify_run_signals() RETURNS TRIGGER AS $$
BEGIN
    PERFORM pg_notify('petunia_signals', NEW.run_id::text);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_notify_run_signals
AFTER INSERT ON run_signals
FOR EACH ROW EXECUTE FUNCTION fn_notify_run_signals();

CREATE OR REPLACE FUNCTION fn_notify_admin_events() RETURNS TRIGGER AS $$
BEGIN
    PERFORM pg_notify('petunia_admin_events', NEW.event_id::text);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_notify_admin_events
AFTER INSERT ON admin_events
FOR EACH ROW EXECUTE FUNCTION fn_notify_admin_events();
