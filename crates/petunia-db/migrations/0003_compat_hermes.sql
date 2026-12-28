-- SPDX-License-Identifier: MIT OR Apache-2.0
-- Phase 3 additive migration: durable state for optional `--compat-hermes` HTTP shim (`SPEC.md` §9).
-- NOTE: `0001_initial_schema.sql` and `0002_claim_guard_metadata.sql` are frozen and untouched.

CREATE TABLE compat_hermes_runs (
    compat_run_id TEXT PRIMARY KEY,
    run_id UUID NOT NULL UNIQUE REFERENCES runs(run_id),
    request_id TEXT NOT NULL UNIQUE REFERENCES requests(request_id),
    profile TEXT NOT NULL,
    user_email TEXT NOT NULL REFERENCES users(email),
    idempotency_key TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    session_id TEXT NOT NULL,
    session_key TEXT NOT NULL,
    admission_id TEXT NOT NULL,
    execution_generation INTEGER NOT NULL DEFAULT 1 CHECK (execution_generation >= 1),
    resolved_unknown_at TIMESTAMPTZ,
    resolved_outcome TEXT CHECK (
        resolved_outcome IS NULL OR resolved_outcome IN ('interrupted', 'completed', 'failed')
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (profile, idempotency_key),
    CONSTRAINT compat_hermes_resolved_pair_check CHECK (
        (resolved_outcome IS NULL) = (resolved_unknown_at IS NULL)
    )
);

CREATE INDEX idx_compat_hermes_runs_profile_session
    ON compat_hermes_runs (profile, session_id, created_at DESC);

CREATE INDEX idx_compat_hermes_runs_profile_run
    ON compat_hermes_runs (profile, compat_run_id);

-- Enforce immutability of compat submission identity, idempotency payload hash, and terminal resolution.
CREATE OR REPLACE FUNCTION fn_compat_hermes_runs_guard() RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'compat_hermes_runs rows are immutable audit records and cannot be deleted';
    END IF;

    IF NEW.compat_run_id IS DISTINCT FROM OLD.compat_run_id
        OR NEW.run_id IS DISTINCT FROM OLD.run_id
        OR NEW.request_id IS DISTINCT FROM OLD.request_id
        OR NEW.profile IS DISTINCT FROM OLD.profile
        OR NEW.user_email IS DISTINCT FROM OLD.user_email
        OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
        OR NEW.payload_sha256 IS DISTINCT FROM OLD.payload_sha256
        OR NEW.session_id IS DISTINCT FROM OLD.session_id
        OR NEW.session_key IS DISTINCT FROM OLD.session_key
        OR NEW.admission_id IS DISTINCT FROM OLD.admission_id
        OR NEW.execution_generation IS DISTINCT FROM OLD.execution_generation
        OR NEW.created_at IS DISTINCT FROM OLD.created_at
    THEN
        RAISE EXCEPTION 'compat_hermes_runs identity fields are immutable';
    END IF;

    IF OLD.resolved_outcome IS NOT NULL
        AND (
            NEW.resolved_outcome IS DISTINCT FROM OLD.resolved_outcome
            OR NEW.resolved_unknown_at IS DISTINCT FROM OLD.resolved_unknown_at
        )
    THEN
        RAISE EXCEPTION 'compat_hermes_runs terminal resolution is immutable once recorded';
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_compat_hermes_runs_guard
BEFORE UPDATE OR DELETE ON compat_hermes_runs
FOR EACH ROW EXECUTE FUNCTION fn_compat_hermes_runs_guard();
