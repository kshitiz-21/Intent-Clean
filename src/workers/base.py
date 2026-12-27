"""Read-only inputs, frozen scoring, and the common worker interface."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from rapidfuzz.distance import Levenshtein

from src.contracts import Issue, Patch, Task, WorkerId
from src.profile import Settings

Value = str | float | bool
Kind = Literal["rank", "regression", "anomaly"]


@dataclass(frozen=True, slots=True)
class Record:
    """One read-only table record or explicit source-header descriptor."""

    id: str
    table: str
    source: str
    values: Mapping[str, str]
    source_row: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True, slots=True)
class SourcePolicy:
    """Independently supplied source semantics used as evidence."""

    currency: str = ""
    date_order: str = ""
    mappings: tuple[tuple[str, str], ...] = ()
    authoritative_fields: tuple[str, ...] = ()
    outlet_namespace: str = ""
    rating_scales: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class ReadOnlySnapshot:
    """Snapshot coordinates and caller-approved policies for a task."""

    id: str
    records: Mapping[str, Record]
    issues: tuple[Issue, ...] = ()
    policies: Mapping[str, SourcePolicy] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(key != row.id for key, row in self.records.items()):
            raise ValueError("Record coordinates do not match the row IDs")
        object.__setattr__(self, "records", MappingProxyType(dict(self.records)))
        object.__setattr__(self, "policies", MappingProxyType(dict(self.policies)))


@dataclass(frozen=True, slots=True)
class Choice:
    """A candidate derived from the observed record and source evidence."""

    value: Value
    features: tuple[float, ...]
    safe: bool = True
    rule_score: float = 0.0
    evidence: tuple[tuple[str, Value], ...] = ()


@dataclass(frozen=True, slots=True)
class Case:
    """One addressed proposal with a fixed set of candidate actions."""

    row: Record
    field: str
    old: Value | None
    action: str
    choices: tuple[Choice, ...]


@dataclass(slots=True)
class FrozenModel:
    """Trusted local mathematical model and optional Platt calibrator."""

    kind: Kind
    estimator: Any
    calibrator: Any = None

    def scores(self, features: Sequence[tuple[float, ...]]) -> np.ndarray:
        """Score the supplied features without updating the model."""

        return model_scores(self.kind, self.estimator, self.calibrator, features)


def model_scores(kind: Kind, estimator: Any, calibrator: Any,
                 features: Sequence[tuple[float, ...]]) -> np.ndarray:
    """Share model inference between validation and runtime."""

    matrix = np.asarray(features, dtype=float)
    if kind == "regression":
        return estimator.predict(matrix)
    if kind == "anomaly":
        return -estimator.decision_function(matrix)
    if hasattr(estimator, "decision_function"):
        score = estimator.decision_function(matrix)
    else:
        probability = np.clip(estimator.predict_proba(matrix)[:, 1], 1e-6, 1 - 1e-6)
        score = np.log(probability / (1 - probability))
    if calibrator is not None:
        return calibrator.predict_proba(score.reshape(-1, 1))[:, 1]
    return 1 / (1 + np.exp(-np.clip(score, -100, 100)))


def digest(path: Path) -> str:
    """Fingerprint a local file."""

    return sha256(path.read_bytes()).hexdigest()


def same(left: str, right: str) -> float:
    """Return equality only for nonblank observed values."""

    return float(bool(left) and left == right)


def shape(text: str) -> tuple[float, ...]:
    """Bounded lexical features without identifiers as model inputs."""

    text = text[:512]
    length = max(1, len(text))
    return (len(text) / 512, sum(char.isdigit() for char in text) / length,
            sum(char.isalpha() for char in text) / length,
            sum(char.isspace() for char in text) / length,
            float("," in text), float("." in text), float("/" in text))


def text_similarity(left: str, right: str) -> float:
    """Normalized edit similarity for two observed strings."""

    return Levenshtein.normalized_similarity(left.casefold(), right.casefold()) if left and right else 0.0


def decision(case: Case, kind: Kind, scores: Sequence[float], threshold: float
             ) -> tuple[Value | None, int | None, float | None]:
    """Apply one score threshold and the same deterministic guards in both modes."""

    if not case.choices:
        return None, None, None
    if kind == "regression":
        estimate = float(scores[0])
        if case.choices[0].safe and math.isfinite(estimate) and 0 <= estimate <= 240 and threshold <= 30:
            return round(estimate, 2), 0, None
        return None, None, None
    ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    best = ranked[0]
    score = float(scores[best])
    if len(ranked) > 1 and math.isclose(score, scores[ranked[1]], abs_tol=1e-8):
        return None, None, None
    choice = case.choices[best]
    if not choice.safe or not math.isfinite(score) or score < threshold:
        return None, None, None
    confidence = None if kind == "anomaly" else min(1.0, max(0.0, score))
    return choice.value, best, confidence


class Worker:
    """Base implementation for a single specialist with frozen weights."""

    id: WorkerId
    kind: Kind = "rank"
    baseline_threshold = 0.5

    def __init__(self, settings: Settings, model: FrozenModel | None = None, *,
                 threshold: float = 0.5, version: str = "rules", status: str = "rules_only") -> None:
        self.settings = settings
        self.model = model
        self.threshold = threshold
        self.version = version
        self.status = status

    def case(self, row: Record, column: str, policy: SourcePolicy, *,
             peers: tuple[tuple[Record, SourcePolicy], ...] = (),
             details: Mapping[str, object] | None = None) -> Case | None:
        """Construct candidates without reading benchmark labels."""

        raise NotImplementedError

    def cases(self, issue: Issue, snapshot: ReadOnlySnapshot) -> list[Case]:
        """Resolve detector observations using snapshot-owned records."""

        observations = issue.evidence.get("observations") or [{"row_ids": issue.row_ids, "details": issue.evidence}]
        result = []
        for observation in observations:
            details = observation.get("details") or {}
            ids = tuple(observation.get("row_ids") or ())
            if not ids and self.id == "W1":
                source = str(issue.evidence.get("source", ""))
                header = str(details.get("raw_header", ""))
                ids = (header_id(source, header),)
            if not ids or any(identifier not in snapshot.records for identifier in ids):
                continue
            rows = [snapshot.records[identifier] for identifier in ids]
            if self.id in {"W5", "W6", "W8"}:
                reference = details.get("reference_row_id")
                if reference in snapshot.records and reference not in ids:
                    rows.append(snapshot.records[reference])
                if len(rows) < 2:
                    continue
                if self.id == "W8":
                    # W8 evaluates every affected observation against current peers.
                    targets = rows
                elif self.id == "W5":
                    # Keep an explicitly approved authoritative observation when supplied.
                    rows.sort(key=lambda row: (bool(snapshot.policies.get(
                        row.source, SourcePolicy()).authoritative_fields), -(row.source_row or 0), row.id))
                    targets = rows[:1]
                else:
                    rows.sort(key=lambda row: (row.table == "outlets", row.id))
                    targets = rows[:1]
            else:
                targets = rows
            for row in targets:
                if row.table != issue.table and self.id != "W6":
                    continue
                policy = snapshot.policies.get(row.source, SourcePolicy())
                peers = tuple((peer, snapshot.policies.get(peer.source, SourcePolicy())) for peer in rows if peer.id != row.id)
                if case := self.case(row, issue.column, policy, peers=peers, details=details):
                    result.append(case)
        return result

    def predict(self, task: Task, readonly_snapshot: ReadOnlySnapshot) -> list[Patch]:
        """Return guarded proposals without editing any source or staged record."""

        if task.worker_id != self.id or task.snapshot != readonly_snapshot.id:
            raise ValueError("Task worker or snapshot does not match")
        if self.kind == "regression" and self.model is None:
            return []
        protected = set(self.settings.schema["record_provenance"]["immutable"])
        case_by_target: dict[tuple[str, str], list[tuple[Case, str]]] = {}
        for issue in readonly_snapshot.issues:
            if (issue.id not in task.issue_ids or issue.snapshot != task.snapshot
                or self.settings.rules["issue_codes"].get(issue.code) != self.id):
                continue
            for case in self.cases(issue, readonly_snapshot):
                case_by_target.setdefault((case.row.id, case.field), []).append((case, issue.id))
        proposals = []
        for (row_id, field_name), addressed in sorted(case_by_target.items()):
            selected = []
            for case, issue_id in addressed:
                forbidden = protected | set(self.settings.schema["tables"].get(case.row.table, {}).get(
                    "protected_fields", []
                ))
                if field_name in forbidden:
                    continue
                features = [choice.features for choice in case.choices]
                scores = self.model.scores(features) if self.model else [choice.rule_score for choice in case.choices]
                value, index, confidence = decision(case, self.kind, scores, self.threshold)
                if value is not None and value != case.old:
                    selected.append((case, issue_id, value, index, confidence))
            if not selected or len({item[2] for item in selected}) != 1:
                continue
            case, issue_id, value, index, confidence = selected[0]
            action = "review" if self.status == "review_only" and self.kind != "anomaly" else case.action
            key = json.dumps([task.snapshot, self.id, row_id, field_name, action, value], sort_keys=True)
            evidence = {"issue_ids": sorted({item[1] for item in selected}), "table": case.row.table,
                        **dict(case.choices[index].evidence)}
            if self.kind == "regression":
                evidence.update({"estimated": True, "residual_p90_minutes": self.threshold})
            proposals.append(Patch(
                patch_id=sha256(key.encode()).hexdigest(), snapshot=task.snapshot, worker_id=self.id,
                model_version=self.version, row_id=row_id, field=field_name, old=case.old, proposed=value,
                confidence=confidence, evidence=evidence, action=action,
            ))
        return proposals


def header_id(source: str, header: str) -> str:
    """Create a stable coordinate for a source header descriptor."""

    return "header:" + sha256(json.dumps([source, header]).encode()).hexdigest()


def preprocessing_digest(model: FrozenModel) -> str:
    """Hash the fitted scaler separately from the serialized model."""

    scaler = model.estimator.named_steps["scale"]
    values = {name: getattr(scaler, name).tolist() for name in ("mean_", "scale_", "var_")}
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
