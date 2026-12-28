-- SPDX-License-Identifier: MIT OR Apache-2.0
-- Phase 2 additive migration: persist credential lane guard attribution and held reservation units
-- directly on `effect_claims` so operator reconciliation derives guard settlement strictly from DB.

ALTER TABLE effect_claims
    ADD COLUMN IF NOT EXISTS guard_key TEXT,
    ADD COLUMN IF NOT EXISTS reserved_units INT NOT NULL DEFAULT 0 CHECK (reserved_units >= 0);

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
        OR NEW.guard_key IS DISTINCT FROM OLD.guard_key
        OR NEW.reserved_units IS DISTINCT FROM OLD.reserved_units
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

    -- Active matching unexpired lease check FIRST.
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
