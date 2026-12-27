"""Route typed issues by taxonomy and use a constrained classifier for ambiguity."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Literal, get_args

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from src.contracts import Issue, Task, WorkerId
from src.detect import settings_digest
from src.profile import FEATURES, Settings

RouteTarget = WorkerId | Literal["REVIEW"]
WORKER_IDS: frozenset[str] = frozenset(get_args(WorkerId))
CONTEXT = ("score", "batch_size", *FEATURES)


@dataclass(frozen=True, slots=True)
class Route:
    """The outcome and evidence for one routed issue."""

    issue_id: str
    destination: RouteTarget
    reason: str
    probability: float | None = None


def issue_features(issue: Issue) -> tuple[str, tuple[float, ...]]:
    """Extract descriptions and bounded, identifier-free detector statistics."""

    observations = issue.evidence.get("observations")
    summaries = []
    if isinstance(observations, (list, tuple)):
        for item in observations:
            if isinstance(item, Mapping) and isinstance(item.get("feature_summary"), Mapping):
                summaries.append(item["feature_summary"])
    if not summaries and isinstance(issue.evidence.get("feature_summary"), Mapping):
        summaries = [issue.evidence["feature_summary"]]
    features = [issue.score, min(math.log1p(len(issue.row_ids)) / 10, 1.0)]
    for name in FEATURES:
        values = [float(s[name]) for s in summaries
                  if type(s.get(name)) in (int, float, bool) and math.isfinite(s[name])]
        features.append(max(-1.0, min(1.0, sum(values) / len(values))) if values else 0.0)
    text = " ".join((issue.table, issue.column, str(issue.evidence.get("grain", ""))[:128],
                     str(issue.evidence.get("description", ""))[:1024],
                     str(issue.evidence.get("prior_failure_reason", ""))[:240]))
    return text, tuple(features)


@dataclass(frozen=True, slots=True)
class RouterModel:
    """Optional JSON-only logistic model trained outside the orchestration run."""

    labels: tuple[RouteTarget, ...]
    vocabulary: dict[str, int]
    idf: list[float]
    weights: list[list[float]]
    intercepts: list[float]
    threshold: float
    config_digest: str

    @classmethod
    def load(cls, path: Path, settings: Settings) -> "RouterModel":
        """Check version, taxonomy, and dimensions before using an artifact."""

        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop("version", None) != 1 or tuple(data.pop("context", ())) != CONTEXT:
            raise ValueError("Unsupported router model feature layout")
        data["labels"] = tuple(data["labels"])
        model = cls(**data)
        size = len(model.vocabulary)
        if (
            model.config_digest != settings_digest(settings)
            or set(model.labels) != {*WORKER_IDS, "REVIEW"}
            or len(model.labels) != 9
            or sorted(model.vocabulary.values()) != list(range(size))
            or size == 0
            or np.asarray(model.weights).shape != (len(model.labels), size + len(CONTEXT))
            or len(model.intercepts) != len(model.labels)
            or len(model.idf) != size
            or not np.isfinite(model.weights).all()
            or not np.isfinite(model.intercepts).all()
            or not np.isfinite(model.idf).all()
            or not 0 <= model.threshold <= 1
        ):
            raise ValueError("Invalid router model or configuration mismatch")
        return model

    def probabilities(self, issues: Sequence[Issue]) -> np.ndarray:
        """Calculate unrenormalized softmax probabilities over all nine classes."""

        pairs = [issue_features(issue) for issue in issues]
        text = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, vocabulary=self.vocabulary)
        text.idf_ = np.asarray(self.idf)
        matrix = hstack((text.transform([item[0] for item in pairs]),
                         csr_matrix([item[1] for item in pairs])), format="csr")
        logits = matrix @ np.asarray(self.weights).T + np.asarray(self.intercepts)
        exponential = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exponential / exponential.sum(axis=1, keepdims=True)


class Router:
    """Batch exact and admitted ambiguous issues without promoting worker models."""

    def __init__(self, settings: Settings | None = None, model: RouterModel | None = None) -> None:
        self.settings = settings or Settings.load()
        self.model = model
        if not set(self.settings.rules["issue_codes"].values()).issubset(WORKER_IDS):
            raise ValueError("Router taxonomy contains an unsupported worker ID")

    def route(self, issues: Sequence[Issue], snapshot: str, *,
              admissible: Mapping[str, Sequence[WorkerId]] | None = None) -> tuple[list[Task], list[Route]]:
        """Route one issue per code and group W1 by source."""

        ids = set()
        decisions: dict[str, Route] = {}
        ambiguous = []
        scopes = admissible or {}
        taxonomy = self.settings.rules["issue_codes"]
        for issue in issues:
            if issue.snapshot != snapshot or not issue.id or issue.id in ids:
                raise ValueError("Issues must have unique IDs and belong to the routed snapshot")
            ids.add(issue.id)
            allowed = set(scopes.get(issue.id, ()))
            if not allowed.issubset(WORKER_IDS):
                raise ValueError("Router allowlist contains an unsupported worker ID")
            if destination := taxonomy.get(issue.code):
                if issue.id in scopes and destination not in allowed:
                    decisions[issue.id] = Route(issue.id, "REVIEW", "known_worker_excluded_by_scope")
                else:
                    decisions[issue.id] = Route(issue.id, destination, "taxonomy")
            elif self.model is not None and allowed:
                ambiguous.append((issue, allowed))
            else:
                decisions[issue.id] = Route(issue.id, "REVIEW", "unsupported_or_unscoped_issue")
        if ambiguous:
            probabilities = self.model.probabilities([issue for issue, _ in ambiguous])
            for (issue, allowed), scores in zip(ambiguous, probabilities, strict=True):
                ranked = [(float(score), label) for label, score in zip(self.model.labels, scores, strict=True)
                          if label == "REVIEW" or label in allowed]
                score, target = max(ranked)
                if target == "REVIEW" or score < self.model.threshold:
                    decisions[issue.id] = Route(issue.id, "REVIEW", "classifier_abstained", score)
                else:
                    decisions[issue.id] = Route(issue.id, target, "classifier", score)

        groups: dict[tuple[WorkerId, str], list[str]] = defaultdict(list)
        for issue in issues:
            target = decisions[issue.id].destination
            if target != "REVIEW":
                source = str(issue.evidence.get("source", "")) if target == "W1" else ""
                groups[target, source].append(issue.id)
        tasks = []
        for (worker, source), members in sorted(groups.items()):
            members.sort()
            payload = json.dumps([snapshot, worker, source, members])
            tasks.append(Task(task_id=sha256(payload.encode()).hexdigest(), worker_id=worker,
                              snapshot=snapshot, issue_ids=members, depends_on=[]))
        return tasks, [decisions[key] for key in sorted(decisions)]
