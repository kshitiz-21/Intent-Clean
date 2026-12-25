import sqlite3
from contextlib import closing

import pytest

from src.store import connect, initialize


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "job.sqlite"
    initialize(path)
    return path


def set_state(db, state):
    db.execute("UPDATE jobs SET state = ? WHERE job_id = 'job'", (state,))


def create_running_job(db):
    db.execute("INSERT INTO jobs (job_id, idempotency_key) VALUES ('job', 'first')")
    set_state(db, "running")


def open_review(db, review_id):
    db.execute(
        "INSERT INTO review_queue (job_id, review_id, issue_id) VALUES ('job', ?, ?)",
        (review_id, review_id),
    )


def test_pending_review_blocks_job_across_connections(database):
    with closing(connect(database)) as writer, closing(connect(database)) as verifier:
        with writer:
            create_running_job(writer)
            set_state(writer, "verifying")
            set_state(writer, "verified")
            open_review(writer, "review-1")
            open_review(writer, "review-2")
        assert verifier.execute("SELECT state FROM jobs").fetchone() == ("verifying",)
        with pytest.raises(sqlite3.IntegrityError, match="pending human review"):
            with verifier:
                set_state(verifier, "committed")
        with pytest.raises(sqlite3.IntegrityError, match="resolve pending human review"):
            with verifier:
                verifier.execute("DELETE FROM review_queue WHERE review_id = 'review-1'")
        with pytest.raises(sqlite3.IntegrityError, match="pending human review"):
            with verifier:
                verifier.execute(
                    "INSERT OR REPLACE INTO jobs (job_id, idempotency_key) VALUES ('job', 'first')"
                )
        with writer:
            writer.execute("UPDATE review_queue SET status = 'approved' WHERE review_id = 'review-1'")
        with pytest.raises(sqlite3.IntegrityError, match="pending human review"):
            with verifier:
                set_state(verifier, "verified")
        with writer:
            writer.execute("UPDATE review_queue SET status = 'rejected' WHERE review_id = 'review-2'")
        with pytest.raises(sqlite3.IntegrityError, match="invalid job state transition"):
            with verifier:
                set_state(verifier, "committed")
        with verifier:
            set_state(verifier, "verified")
            set_state(verifier, "committed")
        assert writer.execute("SELECT state FROM jobs").fetchone() == ("committed",)


def test_job_cannot_start_as_committed_or_skip_verification(database):
    with closing(connect(database)) as db:
        with pytest.raises(sqlite3.IntegrityError, match="must start queued"):
            with db:
                db.execute("INSERT INTO jobs VALUES ('job', 'first', 'committed', 'now')")
        with db:
            create_running_job(db)
        with pytest.raises(sqlite3.IntegrityError, match="invalid job state transition"):
            with db:
                set_state(db, "committed")
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            with db:
                db.execute("INSERT INTO jobs (job_id, idempotency_key) VALUES ('copy', 'first')")


def test_schema_is_idempotent_and_job_deletion_cascades(database):
    with closing(connect(database)) as db:
        with db:
            create_running_job(db)
            open_review(db, "review")
        initialize(database)
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM review_queue").fetchone() == (1,)
        with db:
            db.execute("DELETE FROM jobs WHERE job_id = 'job'")
        assert db.execute("SELECT COUNT(*) FROM review_queue").fetchone() == (0,)
