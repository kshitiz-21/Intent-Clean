"""Protect the shared fields and worker allowlist."""

import pytest
from pydantic import ValidationError

from src.contracts import Issue, Patch, QualityReport, Task


def test_section_12_contracts() -> None:
    issue = Issue(
        id="i1", snapshot="v1", code="FORMAT_AMBIGUOUS_DATE", table="orders",
        row_ids=["r1"], column="OrderDate", evidence={"locale": None}, score=1.0,
    )
    task = Task(issue_ids=[issue.id], worker_id="W2", snapshot="v1", depends_on=[], task_id="t1")
    patch = Patch(
        patch_id="p1", snapshot=task.snapshot, worker_id=task.worker_id, model_version="example",
        row_id="r1", field=issue.column, old="03/04/2026", proposed=None, confidence=None,
        evidence={}, action="review",
    )
    report = QualityReport(
        snapshot=patch.snapshot, score=0.98, metrics={"validity": 0.98}, hard_failures=["raw hash"],
        gates_passed=False, remaining_issues=[issue.id], status="REJECTED",
    )
    assert report.model_dump()["gates_passed"] is False
    with pytest.raises(ValidationError):
        QualityReport.model_validate({**report.model_dump(), "gates_passed": "false"})
    with pytest.raises(ValidationError):
        Task.model_validate({**task.model_dump(), "worker_id": "W9"})
    with pytest.raises(ValidationError):
        Issue.model_validate({**issue.model_dump(), "unknown": 1})
