-- SPDX-License-Identifier: MIT OR Apache-2.0
-- Phase 4 additive schema: durable async review jobs, M365 Graph delta cursors,
-- lease-fenced channel_outbox columns, and DB-enforced taint & admin-approval triggers.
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

-- 2. Durable M365 Graph delta mail poller cursors (`SPEC.md` §8.1)
CREATE TABLE mail_poll_cursors (
    mailbox_upn TEXT PRIMARY KEY,
    delta_link TEXT,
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

-- 4. DB-enforced anti-poisoning trigger on user_memory (`SPEC.md` §6.5 & §10.4)
CREATE OR REPLACE FUNCTION fn_user_memory_external_taint_guard() RETURNS TRIGGER AS $$
DECLARE
    run_is_external BOOLEAN := false;
    prov_is_external BOOLEAN := false;
    sup_trust TEXT;
    sup_origin TEXT;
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
            prov_is_external := COALESCE((NEW.provenance->>'external_evidence')::boolean, false);
        END IF;

        IF run_is_external OR prov_is_external THEN
            IF NEW.trust <> 'external' OR NEW.status <> 'quarantined' THEN
                RAISE EXCEPTION 'user_memory from untrusted external input/evidence MUST be trust=external and status=quarantined (got trust=%, status=%)',
                    NEW.trust, NEW.status;
            END IF;
        END IF;

        RETURN NEW;
    END IF;

    -- UPDATE: forbid automated reviewer or external rows from superseding user/confirmed memory.
    IF OLD.trust IN ('user', 'confirmed')
       AND NEW.superseded_by IS DISTINCT FROM OLD.superseded_by
       AND NEW.superseded_by IS NOT NULL THEN
        SELECT trust, COALESCE(provenance->>'origin', '')
        INTO sup_trust, sup_origin
        FROM user_memory
        WHERE memory_id = NEW.superseded_by;

        IF sup_trust = 'external' OR sup_origin = 'reviewer_auto' THEN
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

-- 5. DB-enforced admin-approval & terminal-immutability guard on skill_proposals & company_skills
CREATE OR REPLACE FUNCTION fn_skill_proposals_admin_guard() RETURNS TRIGGER AS $$
DECLARE
    reviewer TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'skill_proposals rows cannot be deleted';
    END IF;

    IF TG_OP = 'UPDATE' AND OLD.status IN ('approved', 'rejected', 'withdrawn') THEN
        IF NEW IS DISTINCT FROM OLD THEN
            RAISE EXCEPTION 'skill_proposal % is terminal (%) and immutable', OLD.proposal_id, OLD.status;
        END IF;
        RETURN NEW;
    END IF;

    IF NEW.status = 'approved' THEN
        reviewer := lower(COALESCE(BTRIM(NEW.reviewed_by), ''));
        IF reviewer = '' OR NEW.reviewed_at IS NULL THEN
            RAISE EXCEPTION 'skill_proposal % approval requires reviewed_by and reviewed_at', NEW.proposal_id;
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = reviewer AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'skill_proposal % approval requires an active admin reviewer (got %)',
                NEW.proposal_id, reviewer;
        END IF;
    ELSIF NEW.status = 'rejected' THEN
        reviewer := lower(COALESCE(BTRIM(NEW.reviewed_by), ''));
        IF reviewer = '' OR NEW.reviewed_at IS NULL THEN
            RAISE EXCEPTION 'skill_proposal % rejection requires reviewed_by and reviewed_at', NEW.proposal_id;
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = reviewer AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'skill_proposal % rejection requires an active admin reviewer (got %)',
                NEW.proposal_id, reviewer;
        END IF;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_skill_proposals_admin_guard
BEFORE INSERT OR UPDATE OR DELETE ON skill_proposals
FOR EACH ROW EXECUTE FUNCTION fn_skill_proposals_admin_guard();

CREATE OR REPLACE FUNCTION fn_company_skills_admin_guard() RETURNS TRIGGER AS $$
DECLARE
    approver TEXT;
BEGIN
    IF NEW.source = 'admin_approved' THEN
        approver := lower(COALESCE(BTRIM(NEW.approved_by), ''));
        IF approver = '' OR NOT EXISTS (
            SELECT 1 FROM users u
            WHERE u.email = approver AND u.status = 'active' AND u.authority = 'admin'
        ) THEN
            RAISE EXCEPTION 'company_skills admin_approved requires active admin approved_by (got %)',
                COALESCE(NEW.approved_by, '<null>');
        END IF;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_company_skills_admin_guard
BEFORE INSERT OR UPDATE ON company_skills
FOR EACH ROW EXECUTE FUNCTION fn_company_skills_admin_guard();
