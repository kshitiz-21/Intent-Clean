"""SQLite schema for local job metadata, review, and provenance."""

import sqlite3
from contextlib import closing
from pathlib import Path

from src.contracts import ALLOWED_TRANSITIONS, WORKER_ORDER, JobState

_STATE_VALUES = ", ".join(f"'{state.value}'" for state in JobState)
_WORKER_VALUES = ", ".join(f"'{worker}'" for worker in WORKER_ORDER)
_TRANSITION_VALUES = ", ".join(
    f"('{source.value}', '{target.value}')"
    for source, targets in ALLOWED_TRANSITIONS.items()
    for target in sorted(targets)
)

SCHEMA_SQL = f"""
BEGIN;

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL DEFAULT 'queued' CHECK (state IN ({_STATE_VALUES})),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
) STRICT;

CREATE TABLE IF NOT EXISTS source_files (
    job_id TEXT NOT NULL REFERENCES jobs ON DELETE CASCADE,
    source_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    PRIMARY KEY (job_id, source_id)
) STRICT;

CREATE TABLE IF NOT EXISTS snapshots (
    job_id TEXT NOT NULL REFERENCES jobs ON DELETE CASCADE,
    snapshot_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('raw', 'staged', 'verified', 'partial')),
    content_sha256 TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    PRIMARY KEY (job_id, snapshot_id)
) STRICT;

CREATE TABLE IF NOT EXISTS patch_audit (
    job_id TEXT NOT NULL,
    patch_id TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    row_id TEXT NOT NULL,
    field TEXT NOT NULL,
    old_json TEXT NOT NULL CHECK (json_valid(old_json)),
    proposed_json TEXT NOT NULL CHECK (json_valid(proposed_json)),
    worker_id TEXT NOT NULL CHECK (worker_id IN ({_WORKER_VALUES})),
    model_version TEXT NOT NULL,
    confidence REAL CHECK (confidence BETWEEN 0 AND 1),
    evidence_json TEXT NOT NULL CHECK (json_valid(evidence_json)),
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (job_id, patch_id),
    FOREIGN KEY (job_id, snapshot_id) REFERENCES snapshots ON DELETE CASCADE
) STRICT;

CREATE TABLE IF NOT EXISTS quality_reports (
    job_id TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    iteration INTEGER NOT NULL CHECK (iteration BETWEEN 1 AND 5),
    report_json TEXT NOT NULL CHECK (json_valid(report_json)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (job_id, snapshot_id, iteration),
    FOREIGN KEY (job_id, snapshot_id) REFERENCES snapshots ON DELETE CASCADE
) STRICT;

CREATE TABLE IF NOT EXISTS review_queue (
    job_id TEXT NOT NULL REFERENCES jobs ON DELETE CASCADE,
    review_id TEXT NOT NULL,
    issue_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (job_id, review_id)
) STRICT;

CREATE INDEX IF NOT EXISTS pending_reviews ON review_queue (job_id)
    WHERE status = 'pending';

CREATE TRIGGER IF NOT EXISTS jobs_start_queued
BEFORE INSERT ON jobs
WHEN NEW.state <> 'queued'
BEGIN
    SELECT RAISE(ABORT, 'new jobs must start queued');
END;

CREATE TRIGGER IF NOT EXISTS jobs_preserve_pending_on_insert
BEFORE INSERT ON jobs
WHEN EXISTS (
    SELECT 1 FROM jobs AS job
    JOIN review_queue AS review ON review.job_id = job.job_id
    WHERE review.status = 'pending'
      AND (job.job_id = NEW.job_id OR job.idempotency_key = NEW.idempotency_key)
)
BEGIN
    SELECT RAISE(ABORT, 'job has pending human review');
END;

CREATE TRIGGER IF NOT EXISTS jobs_transition
BEFORE UPDATE OF state ON jobs
WHEN NEW.state <> OLD.state
 AND (OLD.state, NEW.state) NOT IN (VALUES {_TRANSITION_VALUES})
BEGIN
    SELECT RAISE(ABORT, 'invalid job state transition');
END;

CREATE TRIGGER IF NOT EXISTS jobs_immutable_identity
BEFORE UPDATE OF job_id, idempotency_key ON jobs
WHEN NEW.job_id <> OLD.job_id OR NEW.idempotency_key <> OLD.idempotency_key
BEGIN
    SELECT RAISE(ABORT, 'job identity is immutable');
END;

CREATE TRIGGER IF NOT EXISTS jobs_block_pending_review
BEFORE UPDATE OF state ON jobs
WHEN NEW.state IN ('verified', 'committed')
 AND EXISTS (
    SELECT 1 FROM review_queue WHERE job_id = OLD.job_id AND status = 'pending'
 )
BEGIN
    SELECT RAISE(ABORT, 'job has pending human review');
END;

CREATE TRIGGER IF NOT EXISTS review_start_pending
BEFORE INSERT ON review_queue
WHEN NEW.status <> 'pending'
 OR NOT EXISTS (
    SELECT 1 FROM jobs
    WHERE job_id = NEW.job_id AND state IN ('running', 'verifying', 'awaiting_review', 'verified')
 )
BEGIN
    SELECT RAISE(ABORT, 'new reviews must be pending on an active job');
END;

CREATE TRIGGER IF NOT EXISTS review_invalidates_verification
AFTER INSERT ON review_queue
BEGIN
    UPDATE jobs SET state = 'verifying' WHERE job_id = NEW.job_id AND state = 'verified';
END;

CREATE TRIGGER IF NOT EXISTS review_resolution
BEFORE UPDATE ON review_queue
WHEN NEW.job_id <> OLD.job_id OR NEW.review_id <> OLD.review_id
 OR NEW.issue_id <> OLD.issue_id OR NEW.created_at <> OLD.created_at
 OR (NEW.status <> OLD.status AND (OLD.status <> 'pending' OR NEW.status = 'pending'))
BEGIN
    SELECT RAISE(ABORT, 'review identity is immutable and resolution is final');
END;

CREATE TRIGGER IF NOT EXISTS review_preserve_pending
BEFORE DELETE ON review_queue
WHEN OLD.status = 'pending' AND EXISTS (SELECT 1 FROM jobs WHERE job_id = OLD.job_id)
BEGIN
    SELECT RAISE(ABORT, 'resolve pending human review before removing it');
END;

COMMIT;
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Open a connection with foreign key enforcement enabled."""
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize(path: str | Path) -> None:
    """Create the Phase 1 schema without changing existing records."""
    with closing(connect(path)) as connection:
        connection.executescript(SCHEMA_SQL)
