-- SPDX-License-Identifier: MIT OR Apache-2.0
-- Additive multimodal support: optional initial ContentBlock array on requests
-- (e.g., inline images submitted via --compat-hermes or multimodal intake).
-- NOTE: Migrations 0001 through 0004 remain frozen and unmodified.

ALTER TABLE requests
    ADD COLUMN IF NOT EXISTS initial_user_blocks JSONB;

-- Extend Trigger 1 (from 0001_initial_schema.sql) so `initial_user_blocks` is immutable
-- post-admission alongside `initial_user_message` and `source_capture`.
CREATE OR REPLACE FUNCTION fn_requests_source_capture_immutable() RETURNS TRIGGER AS $$
BEGIN
    IF OLD.source_capture IS DISTINCT FROM NEW.source_capture
       OR OLD.source_capture_sha256 IS DISTINCT FROM NEW.source_capture_sha256
       OR OLD.initial_user_message IS DISTINCT FROM NEW.initial_user_message
       OR OLD.initial_user_blocks IS DISTINCT FROM NEW.initial_user_blocks
       OR OLD.ingested_untrusted_external IS DISTINCT FROM NEW.ingested_untrusted_external THEN
        RAISE EXCEPTION 'requests.source_capture, source_capture_sha256, initial_user_message, and initial_user_blocks are immutable';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
