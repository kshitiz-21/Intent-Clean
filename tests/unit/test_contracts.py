import pytest
from pydantic import ValidationError

from src.contracts import Issue, JobState, Patch, QualityReport, Task

ISSUE = {
    "id": "issue-1", "snapshot": "base", "code": "TYPE", "table": "orders",
    "row_ids": ["row-1"], "column": "gross_amount", "evidence": {"declared": True},
    "score": 0.75,
}
TASK = {
    "issue_ids": ["issue-1"], "worker_id": "W2", "snapshot": "base",
    "depends_on": [], "task_id": "task-1",
}
PATCH = {
    "patch_id": "patch-1", "snapshot": "base", "worker_id": "W2",
    "model_version": "test", "row_id": "row-1", "field": "gross_amount",
    "old": "1", "proposed": 1, "confidence": None,
    "evidence": {"parser": "decimal"}, "action": "replace",
}
REPORT = {
    "snapshot": "candidate", "score": 0.98, "metrics": {"completeness": None},
    "hard_failures": [], "remaining_issues": ["issue-1"],
    "blocking_issues": ["issue-1"], "status": "awaiting_review",
}


@pytest.mark.parametrize(
    ("model", "payload", "wrong_field", "wrong_value"),
    [
        (Issue, ISSUE, "score", "0.75"),
        (Issue, ISSUE, "score", 1),
        (Issue, ISSUE, "row_ids", ["row-1", 2]),
        (Issue, ISSUE, "evidence", [("declared", True)]),
        (Task, TASK, "depends_on", ()),
        (Task, TASK, "worker_id", "W9"),
        (Task, TASK, "worker_id", b"W2"),
        (Patch, PATCH, "worker_id", "W0"),
        (Patch, PATCH, "proposed", object()),
        (Patch, PATCH, "confidence", True),
        (QualityReport, REPORT, "blocking_issues", ["issue-1", 2]),
        (QualityReport, REPORT, "score", float("nan")),
    ],
)
def test_strict_contracts(model, payload, wrong_field, wrong_value):
    assert model.model_validate(payload).model_dump() == payload
    with pytest.raises(ValidationError):
        model.model_validate({**payload, wrong_field: wrong_value})
    with pytest.raises(ValidationError):
        model.model_validate({**payload, "unexpected": True})


def test_quality_report_requires_blocking_issues():
    payload = REPORT.copy()
    del payload["blocking_issues"]
    with pytest.raises(ValidationError, match="blocking_issues"):
        QualityReport.model_validate(payload)


def test_review_must_go_through_verification():
    assert JobState.AWAITING_REVIEW.can_transition_to(JobState.VERIFYING)
    assert not JobState.AWAITING_REVIEW.can_transition_to(JobState.COMMITTED)
    assert JobState.VERIFIED.can_transition_to(JobState.COMMITTED)
    assert not JobState.COMMITTED.can_transition_to(JobState.RUNNING)
