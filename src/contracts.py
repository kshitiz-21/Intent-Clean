"""Shared Phase 1 records for IntentClean."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

WorkerId = Literal["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8"]
Probability = Annotated[float, Field(ge=0, le=1)]


class Contract(BaseModel):
    """Reject unknown fields and unintended input coercion."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Issue(Contract):
    """One issue affecting a batch of source rows."""

    id: str
    snapshot: str
    code: str
    table: str
    row_ids: list[str]
    column: str
    evidence: dict[str, object]
    score: Probability


class Task(Contract):
    """One worker assignment against a snapshot."""

    issue_ids: list[str]
    worker_id: WorkerId
    snapshot: str
    depends_on: list[str]
    task_id: str


class Patch(Contract):
    """One proposed change against an observed row value."""

    patch_id: str
    snapshot: str
    worker_id: WorkerId
    model_version: str
    row_id: str
    field: str
    old: object
    proposed: object
    confidence: Probability | None
    evidence: dict[str, object]
    action: str


class QualityReport(Contract):
    """Quality verdict and independent gate result for a snapshot."""

    snapshot: str
    score: Probability
    metrics: dict[str, object]
    hard_failures: list[str]
    gates_passed: bool
    remaining_issues: list[str]
    status: str
