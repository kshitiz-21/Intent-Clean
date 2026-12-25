"""Measure one supplied candidate on explicit training and evaluation splits."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Protocol

from src.contracts import WORKER_ORDER, WorkerID
from training.features import FeatureExtractor, FeatureMatrix, FeatureRecord

class Candidate[Label](Protocol):
    def fit(self, features: FeatureMatrix, labels: Sequence[Label]) -> object: ...

    def predict(self, features: FeatureMatrix) -> Sequence[Label]: ...


@dataclass(frozen=True)
class BenchmarkResult:
    worker_id: WorkerID
    candidate_name: str
    feature_version: str
    training_rows: int
    evaluation_rows: int
    fit_seconds: float
    predict_seconds: float
    metrics: Mapping[str, float]


def benchmark[Label](
    *,
    worker_id: WorkerID,
    candidate_name: str,
    extractor: FeatureExtractor,
    candidate: Candidate[Label],
    train_records: Sequence[FeatureRecord],
    train_labels: Sequence[Label],
    evaluation_records: Sequence[FeatureRecord],
    evaluation_labels: Sequence[Label],
    score: Callable[[Sequence[Label], Sequence[Label]], Mapping[str, float]],
) -> BenchmarkResult:
    """Fit only on training rows and score predictions against evaluation labels."""
    if worker_id not in WORKER_ORDER:
        raise ValueError(f"unknown worker ID: {worker_id}")
    if not train_records or len(train_records) != len(train_labels):
        raise ValueError("training records and labels must have equal, nonzero length")
    if not evaluation_records or len(evaluation_records) != len(evaluation_labels):
        raise ValueError("evaluation records and labels must have equal, nonzero length")

    started = perf_counter()
    extractor.fit(train_records)
    candidate.fit(extractor.transform(train_records), train_labels)
    fit_seconds = perf_counter() - started

    started = perf_counter()
    predictions = candidate.predict(extractor.transform(evaluation_records))
    predict_seconds = perf_counter() - started
    if len(predictions) != len(evaluation_labels):
        raise ValueError("expected one prediction per evaluation row")

    metrics = dict(score(evaluation_labels, predictions))
    if not metrics or any(not isfinite(value) for value in metrics.values()):
        raise ValueError("scorer must return at least one metric with finite values")

    return BenchmarkResult(
        worker_id=worker_id,
        candidate_name=candidate_name,
        feature_version=extractor.version,
        training_rows=len(train_records),
        evaluation_rows=len(evaluation_records),
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        metrics=metrics,
    )
