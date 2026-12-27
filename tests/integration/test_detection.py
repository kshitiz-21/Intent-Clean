"""Guard Phase 2 partition, feature, and saved-artifact boundaries."""

from collections.abc import Iterator
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from src.contracts import Issue
from src.detect import Detector
from src.profile import Profiler, RawRow, Settings, Source
import training.detector as training
from training.features import Examples, synthetic_examples, uci_examples


def test_partition_boundary_rejects_test_and_redirects(tmp_path: Path) -> None:
    profiler = Profiler()
    with pytest.raises(ValueError, match="only open train and validation"):
        synthetic_examples(tmp_path, "test", 5, profiler)
    with pytest.raises(ValueError, match="only open train and validation"):
        uci_examples(tmp_path, "test", 5, 42, profiler)
    scenario = tmp_path / "scenarios" / "05pct"
    scenario.mkdir(parents=True)
    (scenario / "test").mkdir()
    (scenario / "train").symlink_to(scenario / "test", target_is_directory=True)
    with pytest.raises(ValueError, match="must not redirect"):
        synthetic_examples(tmp_path, "train", 5, profiler)


def test_benchmark_coordinates_and_source_names_are_not_features() -> None:
    profiler = Profiler()
    row = RawRow("uuid-a", {"external_order_id": "0007", "placed_at": "03/04/2026",
                            "gross_amount": "INR 600", "row_id": "manifest-positive",
                            "source_file_hash": "123", "source_id": "site-5pct"})
    source = Source("some/5pct/file.csv", "orders", tuple(row.values), (row,))
    alternate = replace(row, id="uuid-b", values={
        **row.values, "row_id": "completely different", "source_file_hash": "9", "source_id": "other-source",
    })
    first = profiler.build([source]).candidates
    second = profiler.build([replace(source, key="other/20pct/other.xlsx", rows=(alternate,))]).candidates
    assert [(item.code, item.features) for item in first] == [(item.code, item.features) for item in second]
    assert any(left.key != right.key for left, right in zip(first, second, strict=True))


def test_same_seed_and_grouped_cv_reproduce_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings.load()
    profiler = Profiler(settings)
    source = Source("orders", "orders", ("status",), (RawRow("r", {"status": "delivrd"}),))
    example = next(item for item in profiler.build([source]).candidates if item.code == "SEMANTIC_STATUS_TYPO")
    observations, groups, positives = [], [], set()
    for group in range(6):
        for index in range(12):
            key = ("cell", f"{group}/{index}", "status")
            positive = index % 2 == 0
            observations.append(replace(example, key=key, features=(float(positive), *example.features[1:])))
            groups.append(f"synthetic:{group}")
            if positive:
                positives.add((example.code, key))
    batch = Examples(observations, groups, positives, frozenset({example.code}), set(), 0.0, 72)
    folds = []

    class GuardedGroupKFold(GroupKFold):
        def split(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
            for train, held in super().split(X, y, groups):
                assert not (set(groups[train]) & set(groups[held]))
                folds.append(len(held))
                yield train, held

    monkeypatch.setattr(training, "GroupKFold", GuardedGroupKFold)
    first = training.fit([batch], 14, settings)
    second = training.fit([batch], 14, settings)
    expected, repeated = tmp_path / "model.json", tmp_path / "repeat.json"
    first.save(expected)
    second.save(repeated)
    assert folds == [24] * 6
    assert example.code in first.models
    assert expected.read_bytes() == repeated.read_bytes()
    assert Detector.load(expected, settings) == first


def test_cli_writes_only_issue_contracts_and_preserves_the_source(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "fixtures" / "pos_mg_road.csv"
    original = source.read_bytes()
    output = tmp_path / "issues.json"
    subprocess.run([sys.executable, "-m", "src.detect", str(source), "--mode", "rules",
                    "--output", str(output)], check=True, capture_output=True)
    issues = [Issue.model_validate(item) for item in json.loads(output.read_bytes())]
    assert {"FORMAT_AMBIGUOUS_DATE", "SEMANTIC_STATUS_TYPO", "FORMAT_CURRENCY_TEXT"} <= {
        issue.code for issue in issues
    }
    assert source.read_bytes() == original


def test_scoring_carries_verified_errors_through_replayed_rows(tmp_path: Path) -> None:
    from training.features import _synthetic_truth

    (tmp_path / "manifest.json").write_text(json.dumps([{
        "issue_code": "FORMAT_CURRENCY_TEXT", "operation": "cell", "row_id": "original",
        "field": "gross_amount",
    }]), encoding="utf-8")
    (tmp_path / "gold.json").write_text(json.dumps({
        "conflicts": [{"conflict": True, "row_ids": ["original", "secondary"]}],
        "duplicate_pairs": [
            {"duplicate": True, "reason": "repeated_export", "row_ids": ["original", "replay"]},
            {"duplicate": True, "reason": "overlapping_export", "row_ids": ["original", "secondary"]},
        ],
        "legitimate_anomalies": [{"row_ids": ["original"], "field": "gross_amount"}],
    }), encoding="utf-8")
    positives, genuine = _synthetic_truth(tmp_path)
    assert ("FORMAT_CURRENCY_TEXT", ("cell", "replay", "gross_amount")) in positives
    assert ("CONFLICT_ORDER_STATUS", ("pair", "replay", "secondary", "status")) in positives
    assert ("ANOMALY_AMOUNT_SPIKE", ("cell", "replay", "gross_amount")) in genuine
    assert ("DUPLICATE_EXPORT_ROW", ("pair", "original", "secondary", "external_order_id")) not in positives
