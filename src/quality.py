"""Reporting metrics derived from the verifier's observed checks."""

from dataclasses import dataclass

DATA_WEIGHTS = {"C": .20, "V": .25, "S": .25, "U": .15, "H": .15}


@dataclass(frozen=True)
class DataQuality:
    """Counts for the report index and distinct affected input records."""

    dimensions: dict[str, tuple[int, int]]
    records: tuple[int, int]
    actionable_sites: frozenset[tuple]

    def report(self) -> dict:
        """Exclude inapplicable dimensions and expose the underlying counts."""
        metrics = {key: passed / total if total else None
                   for key, (passed, total) in self.dimensions.items()}
        weight = sum(DATA_WEIGHTS[key] for key, value in metrics.items() if value is not None)
        points = sum(DATA_WEIGHTS[key] * value for key, value in metrics.items() if value is not None)
        return {"index": points / weight if weight else None, "metrics": metrics,
                "denominators": self.dimensions, "record_counts": self.records}
