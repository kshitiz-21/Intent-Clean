"""Shared feature-extractor interface for comparable offline candidates."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import JsonValue

FeatureRecord = Mapping[str, JsonValue]
FeatureMatrix = Sequence[Sequence[float]]


class FeatureExtractor(Protocol):
    version: str
    feature_names: tuple[str, ...]

    def fit(self, records: Sequence[FeatureRecord]) -> None:
        """Learn feature parameters from the training split only."""

    def transform(self, records: Sequence[FeatureRecord]) -> FeatureMatrix:
        """Return one numeric row per record in feature_names order."""
