"""Records passed across IntentClean stages."""

from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue

WorkerID = Literal["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8"]
WORKER_ORDER: tuple[WorkerID, ...] = ("W1", "W2", "W4", "W6", "W5", "W8", "W3", "W7")


def _require_float(value: object) -> float:
    if not isinstance(value, float):
        raise ValueError("expected a float")
    return value


UnitScore = Annotated[float, Field(ge=0.0, le=1.0), BeforeValidator(_require_float)]


class Contract(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, validate_assignment=True
    )


class Issue(Contract):
    id: str
    snapshot: str
    code: str
    table: str
    row_ids: list[str]
    column: str
    evidence: dict[str, JsonValue]
    score: UnitScore


class Task(Contract):
    issue_ids: list[str]
    worker_id: WorkerID
    snapshot: str
    depends_on: list[str]
    task_id: str


class Patch(Contract):
    patch_id: str
    snapshot: str
    worker_id: WorkerID
    model_version: str
    row_id: str
    field: str
    old: JsonValue
    proposed: JsonValue
    confidence: UnitScore | None
    evidence: dict[str, JsonValue]
    action: str


class QualityReport(Contract):
    snapshot: str
    score: UnitScore
    metrics: dict[str, JsonValue]
    hard_failures: list[str]
    remaining_issues: list[str]
    blocking_issues: list[str]
    status: str


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    VERIFYING = "verifying"
    AWAITING_REVIEW = "awaiting_review"
    VERIFIED = "verified"
    COMMITTED = "committed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def can_transition_to(self, target: "JobState") -> bool:
        return target in ALLOWED_TRANSITIONS[self]


ALLOWED_TRANSITIONS = MappingProxyType({
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.FAILED, JobState.CANCELLED}),
    JobState.RUNNING: frozenset({
        JobState.VERIFYING, JobState.AWAITING_REVIEW, JobState.PARTIAL,
        JobState.FAILED, JobState.CANCELLED,
    }),
    JobState.VERIFYING: frozenset({
        JobState.RUNNING, JobState.AWAITING_REVIEW, JobState.VERIFIED, JobState.PARTIAL,
        JobState.FAILED, JobState.CANCELLED,
    }),
    JobState.AWAITING_REVIEW: frozenset({
        JobState.VERIFYING, JobState.PARTIAL, JobState.FAILED, JobState.CANCELLED,
    }),
    JobState.VERIFIED: frozenset({
        JobState.COMMITTED, JobState.VERIFYING, JobState.FAILED, JobState.CANCELLED,
    }),
    JobState.COMMITTED: frozenset(),
    JobState.PARTIAL: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
})
