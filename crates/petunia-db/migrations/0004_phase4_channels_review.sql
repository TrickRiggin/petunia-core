-- SPDX-License-Identifier: MIT OR Apache-2.0
-- Phase 4 additive schema: durable async review jobs, lease-fenced M365 Graph delta cursors,
-- lease-fenced channel_outbox columns, MVCC commit-ordered admin_events, and DB-enforced
-- taint, cross-user isolation, and admin-actor approval triggers.
-- NOTE: Migrations 0001, 0002, and 0003 are frozen and unmodified.

-- 1. Durable async post-run memory & skill review jobs (`SPEC.md` §6.5)
CREATE TABLE review_jobs (
    review_job_id UUID PRIMARY KEY,
    run_id UUID NOT NULL UNIQUE REFERENCES runs(run_id),
    request_id TEXT NOT NULL REFERENCES requests(request_id),
    user_email TEXT NOT NULL REFERENCES users(email),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN (
        'pending', 'running', 'completed', 'failed', 'skipped'
    )),
    lease_owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    attempt_count INT NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    actions_applied JSONB NOT NULL DEFAULT '[]'::jsonb,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE INDEX idx_review_jobs_pending
    ON review_jobs (status, created_at ASC)
    WHERE status IN ('pending', 'running');

-- Enforce strict (run_id, request_id, user_email) ownership consistency on review_jobs so a
-- review job can NEVER cross users or swap a tainted request for an untainted one.
CREATE OR REPLACE FUNCTION fn_review_jobs_integrity() RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF OLD.review_job_id IS DISTINCT FROM NEW.review_job_id
           OR OLD.run_id IS DISTINCT FROM NEW.run_id
           OR OLD.request_id IS DISTINCT FROM NEW.request_id
           OR OLD.user_email IS DISTINCT FROM NEW.user_email THEN
            RAISE EXCEPTION 'review_jobs identity (review_job_id, run_id, request_id, user_email) is immutable';
        END IF;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM runs r
        WHERE r.run_id = NEW.run_id
          AND r.request_id = NEW.request_id
          AND r.user_email = NEW.user_email
          AND r.run_kind = 'primary'
    ) THEN
        RAISE EXCEPTION 'review_job % rejected: (run_id=%, request_id=%, user_email=%) does not match a primary run',
            NEW.review_job_id, NEW.run_id, NEW.request_id, NEW.user_email;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_review_jobs_integrity
BEFORE INSERT OR UPDATE ON review_jobs
FOR EACH ROW EXECUTE FUNCTION fn_review_jobs_integrity();

CREATE OR REPLACE FUNCTION fn_notify_review_jobs() RETURNS TRIGGER AS $$
BEGIN
    IF NEW.status = 'pending' AND (TG_OP = 'INSERT' OR OLD.status IS DISTINCT FROM 'pending') THEN
        PERFORM pg_notify('petunia_reviews', NEW.review_job_id::text);
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_notify_review_jobs
AFTER INSERT OR UPDATE OF status ON review_jobs
FOR EACH ROW EXECUTE FUNCTION fn_notify_review_jobs();

-- 2. Durable, lease-fenced M365 Graph delta mail poller cursors (`SPEC.md` §8.1)
CREATE TABLE mail_poll_cursors (
    mailbox_upn TEXT PRIMARY KEY,
    delta_link TEXT,
    lease_owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    last_polled_at TIMESTAMPTZ,
    last_error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. Multi-replica lease & backoff columns on channel_outbox (`SPEC.md` §8.1)
ALTER TABLE channel_outbox
    ADD COLUMN IF NOT EXISTS lease_owner TEXT,
    ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE INDEX IF NOT EXISTS idx_channel_outbox_due
    ON channel_outbox (status, next_attempt_at ASC)
    WHERE status IN ('pending', 'sending');

CREATE OR REPLACE FUNCTION fn_notify_channel_outbox() RETURNS TRIGGER AS $$
BEGIN
    IF NEW.status = 'pending' AND (TG_OP = 'INSERT' OR OLD.status IS DISTINCT FROM 'pending') THEN
        PERFORM pg_notify('petunia_outbox', NEW.outbox_id::text);
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_notify_channel_outbox
AFTER INSERT OR UPDATE OF status ON channel_outbox
FOR EACH ROW EXECUTE FUNCTION fn_notify_channel_outbox();

-- 4. MVCC commit-visibility watermark on admin_events so BIGSERIAL out-of-order commits
--    can NEVER be skipped by SSE tailers or Last-Event-ID replay (`SPEC.md` §8.2).
ALTER TABLE admin_events
    ADD COLUMN IF NOT EXISTS commit_xid XID8 NOT NULL DEFAULT pg_current_xact_id();

-- 5. DB-enforced anti-poisoning & cross-user guard on user_memory (`SPEC.md` §§6.5, 10.4)
CREATE OR REPLACE FUNCTION fn_user_memory_external_taint_guard() RETURNS TRIGGER AS $$
DECLARE
    run_is_external BOOLEAN := false;
    prov_is_external BOOLEAN := false;
    prov_has_risky_flag BOOLEAN := false;
    sup_trust TEXT;
    sup_origin TEXT;
    sup_user TEXT;
    actor TEXT;
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.source_run_id IS NOT NULL THEN
            SELECT COALESCE(req.ingested_untrusted_external, false)
            INTO run_is_external
            FROM runs r
            JOIN requests req ON req.request_id = r.request_id
            WHERE r.run_id = NEW.source_run_id;
        END IF;

        IF NEW.provenance IS NOT NULL AND jsonb_typeof(NEW.provenance) = 'object' THEN
            IF NEW.provenance ? 'external_evidence' THEN
                prov_is_external := lower(BTRIM(COALESCE(NEW.provenance->>'external_evidence', 'false')))
                    NOT IN ('', 'false', '0', 'f', 'no');
            END IF;
            IF jsonb_typeof(NEW.provenance->'risk_flags') = 'array' THEN
                SELECT EXISTS (
                    SELECT 1
                    FROM jsonb_array_elements_text(NEW.provenance->'risk_flags') AS f(flag)
                    WHERE f.flag IN ('external_evidence', 'injection_attempt', 'directive_language', 'secrets')
                ) INTO prov_has_risky_flag;
            END IF;
        END IF;

        IF run_is_external OR prov_is_external OR prov_has_risky_flag THEN
            IF NEW.trust <> 'external' OR NEW.status <> 'quarantined' THEN
                RAISE EXCEPTION 'user_memory from untrusted external input, external evidence, or risky flags MUST be trust=external and status=quarantined (got trust=%, status=%)',
                    NEW.trust, NEW.status;
            END IF;
        END IF;

        IF (NEW.status = 'superseded') <> (NEW.superseded_by IS NOT NULL) THEN
            RAISE EXCEPTION 'user_memory status=superseded requires non-null superseded_by (and vice versa)';
        END IF;

        IF NEW.superseded_by IS NOT NULL THEN
            IF NEW.superseded_by = NEW.memory_id THEN
                RAISE EXCEPTION 'user_memory % cannot supersede itself', NEW.memory_id;
            END IF;

            SELECT user_email, trust, COALESCE(provenance->>'origin', '')
            INTO sup_user, sup_trust, sup_origin
            FROM user_memory
            WHERE memory_id = NEW.superseded_by;

            IF sup_user IS NULL OR sup_user <> NEW.user_email THEN
                RAISE EXCEPTION 'user_memory % cannot be superseded by cross-user or missing memory %',
                    NEW.memory_id, NEW.superseded_by;
            END IF;

            IF NEW.trust IN ('user', 'confirmed')
               AND (sup_trust = 'external' OR sup_origin = 'reviewer_auto') THEN
                RAISE EXCEPTION 'automated reviewer or external memory (%) cannot supersede % memory (%)',
                    NEW.superseded_by, NEW.trust, NEW.memory_id;
            END IF;
        END IF;

        RETURN NEW;
    END IF;

    -- UPDATE checks
    IF NEW.user_email <> OLD.user_email THEN
        RAISE EXCEPTION 'user_memory % user_email is immutable', OLD.memory_id;
    END IF;

    IF (NEW.status = 'superseded') <> (NEW.superseded_by IS NOT NULL) THEN
        RAISE EXCEPTION 'user_memory % status=superseded requires non-null superseded_by (and vice versa)',
            OLD.memory_id;
    END IF;

    -- Non-active (quarantined/archived/superseded) rows cannot be activated without an audited
    -- active admin actor (prevents quarantined -> archived -> active bypasses; trust='external'
    -- rows can NEVER become active due to 0001 CHECK constraint).
    IF OLD.status <> 'active' AND NEW.status = 'active' THEN
        actor := lower(BTRIM(COALESCE(current_setting('petunia.admin_actor', true), '')));
        IF actor = '' OR NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = actor AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'user_memory % activation from % to active requires an audited active admin actor',
                OLD.memory_id, OLD.status;
        END IF;
    END IF;

    IF NEW.superseded_by IS NOT NULL THEN
        IF NEW.superseded_by = OLD.memory_id THEN
            RAISE EXCEPTION 'user_memory % cannot supersede itself', OLD.memory_id;
        END IF;

        SELECT user_email, trust, COALESCE(provenance->>'origin', '')
        INTO sup_user, sup_trust, sup_origin
        FROM user_memory
        WHERE memory_id = NEW.superseded_by;

        IF sup_user IS NULL OR sup_user <> OLD.user_email THEN
            RAISE EXCEPTION 'user_memory % cannot be superseded by cross-user or missing memory %',
                OLD.memory_id, NEW.superseded_by;
        END IF;

        IF OLD.trust IN ('user', 'confirmed')
           AND (sup_trust = 'external' OR sup_origin = 'reviewer_auto') THEN
            RAISE EXCEPTION 'automated reviewer or external memory (%) cannot supersede % memory (%)',
                NEW.superseded_by, OLD.trust, OLD.memory_id;
        END IF;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_user_memory_external_taint_guard
BEFORE INSERT OR UPDATE ON user_memory
FOR EACH ROW EXECUTE FUNCTION fn_user_memory_external_taint_guard();

-- Prevent concurrent writers from inserting duplicate active trusted facts for the same
-- `(user_email, lower(subject_key))`.
CREATE UNIQUE INDEX IF NOT EXISTS idx_user_memory_active_subject
    ON user_memory (user_email, lower(subject_key))
    WHERE status = 'active' AND trust IN ('user', 'confirmed');

-- 6. DB-enforced admin-actor approval, scope invariant & terminal-immutability on skill_proposals
CREATE OR REPLACE FUNCTION fn_skill_proposals_admin_guard() RETURNS TRIGGER AS $$
DECLARE
    reviewer TEXT;
    actor TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'skill_proposals rows cannot be deleted';
    END IF;

    -- Enforce scope <-> target_user_email invariant
    IF (NEW.scope = 'user' AND NEW.target_user_email IS NULL)
       OR (NEW.scope = 'company' AND NEW.target_user_email IS NOT NULL) THEN
        RAISE EXCEPTION 'skill_proposal % violates scope/target_user_email invariant (scope=%, target_user_email=%)',
            NEW.proposal_id, NEW.scope, COALESCE(NEW.target_user_email, '<null>');
    END IF;

    IF TG_OP = 'UPDATE' AND OLD.status IN ('approved', 'rejected', 'withdrawn') THEN
        IF NEW IS DISTINCT FROM OLD THEN
            RAISE EXCEPTION 'skill_proposal % is terminal (%) and immutable', OLD.proposal_id, OLD.status;
        END IF;
        RETURN NEW;
    END IF;

    IF NEW.status IN ('approved', 'rejected') THEN
        reviewer := lower(COALESCE(BTRIM(NEW.reviewed_by), ''));
        actor := lower(BTRIM(COALESCE(current_setting('petunia.admin_actor', true), '')));
        IF reviewer = '' OR NEW.reviewed_at IS NULL THEN
            RAISE EXCEPTION 'skill_proposal % % requires reviewed_by and reviewed_at', NEW.proposal_id, NEW.status;
        END IF;
        IF actor = '' OR actor <> reviewer THEN
            RAISE EXCEPTION 'skill_proposal % % requires authenticated petunia.admin_actor matching reviewed_by (%)',
                NEW.proposal_id, NEW.status, reviewer;
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = reviewer AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'skill_proposal % % requires an active admin reviewer (got %)',
                NEW.proposal_id, NEW.status, reviewer;
        END IF;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_skill_proposals_admin_guard
BEFORE INSERT OR UPDATE OR DELETE ON skill_proposals
FOR EACH ROW EXECUTE FUNCTION fn_skill_proposals_admin_guard();

-- 7. DB-enforced version immutability, no-DELETE, admin-actor insert, and offboarding-safe
--    deactivation on company_skills (`SPEC.md` §§6.5, 10.4).
CREATE OR REPLACE FUNCTION fn_company_skills_admin_guard() RETURNS TRIGGER AS $$
DECLARE
    approver TEXT;
    actor TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'company_skills rows are versioned and cannot be deleted; deactivate instead';
    END IF;

    IF TG_OP = 'UPDATE' THEN
        -- Lock every immutable versioned field so skills can NEVER be silently edited in place.
        IF OLD.skill_id IS DISTINCT FROM NEW.skill_id
           OR OLD.slug IS DISTINCT FROM NEW.slug
           OR OLD.version IS DISTINCT FROM NEW.version
           OR OLD.description IS DISTINCT FROM NEW.description
           OR OLD.body_markdown IS DISTINCT FROM NEW.body_markdown
           OR OLD.content_sha256 IS DISTINCT FROM NEW.content_sha256
           OR OLD.min_authority_rank IS DISTINCT FROM NEW.min_authority_rank
           OR OLD.source IS DISTINCT FROM NEW.source
           OR OLD.approved_by IS DISTINCT FROM NEW.approved_by
           OR OLD.created_at IS DISTINCT FROM NEW.created_at THEN
            RAISE EXCEPTION 'company_skills % version columns are immutable; insert a new version instead',
                OLD.skill_id;
        END IF;

        -- Only allow active: true -> false deactivation by an active admin actor (never re-check
        -- historical OLD.approved_by so offboarding a prior admin never bricks future updates!).
        IF OLD.active IS DISTINCT FROM NEW.active THEN
            IF NOT (OLD.active = true AND NEW.active = false) THEN
                RAISE EXCEPTION 'company_skills % only supports active true -> false deactivation',
                    OLD.skill_id;
            END IF;
            actor := lower(BTRIM(COALESCE(current_setting('petunia.admin_actor', true), '')));
            IF actor = '' OR NOT EXISTS (
                SELECT 1 FROM users u
                WHERE u.email = actor AND u.status = 'active' AND u.authority = 'admin'
            ) THEN
                RAISE EXCEPTION 'company_skills % deactivation requires an authenticated active admin actor',
                    OLD.skill_id;
            END IF;
        END IF;

        RETURN NEW;
    END IF;

    -- INSERT
    IF NEW.source = 'admin_approved' THEN
        approver := lower(COALESCE(BTRIM(NEW.approved_by), ''));
        actor := lower(BTRIM(COALESCE(current_setting('petunia.admin_actor', true), '')));
        IF approver = '' OR actor = '' OR actor <> approver OR NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = approver AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'company_skills admin_approved requires authenticated active admin actor matching approved_by (got %)',
                COALESCE(NEW.approved_by, '<null>');
        END IF;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_company_skills_admin_guard
BEFORE INSERT OR UPDATE OR DELETE ON company_skills
FOR EACH ROW EXECUTE FUNCTION fn_company_skills_admin_guard();
