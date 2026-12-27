"""Check split restrictions, scoring and deterministic specialist fitting."""

from pathlib import Path

import numpy as np
import pytest

from src.profile import Settings
from src.workers.base import Case, Choice, Record
from training.benchmark import _rates
from training.freeze import Spec, _fit, _groups, _metrics, _scores
from training.worker_data import Example, worker_examples


def test_zero_support_is_not_reported_as_a_measured_f1() -> None:
    assert _rates(0, 0, 0, applicable=True)["f1"] is None
    assert _rates(0, 4, 0, applicable=True)["false_positives"] == 4
    assert _rates(0, 0, 4, applicable=True)["f1"] == 0.0


def test_worker_data_refuses_the_test_partition(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only open train and validation"):
        worker_examples(tmp_path, tmp_path, "test", 42, Settings.load())


def test_seeded_worker_preserves_predictions_and_group_isolation() -> None:
    examples = []
    for site in range(6):
        for item in range(12):
            label = item % 2 == 0
            row = Record(f"{site}/{item}", "orders", str(site), {})
            case = Case(row, "duplicate_of", None, "soft_duplicate", (
                Choice("original", (float(label), item / 12), True, float(label)),
            ))
            examples.append(Example(case, f"synthetic:{site}", "original" if label else None, label))
    fitting, calibration = _groups(examples, 42)
    assert not ({item.group for item in fitting} & {item.group for item in calibration})
    spec = Spec("random_forest")
    first, _ = _fit(spec, "rank", fitting, calibration, 42)
    second, _ = _fit(spec, "rank", fitting, calibration, 42)
    actual, repeated = (_scores(model, calibration, "rank", 0) for model in (first, second))
    np.testing.assert_array_equal(actual, repeated)
    assert _metrics(calibration, actual, "W5", 0.5, 1.0)["repair_precision"] == 1.0


def test_pending_registry_does_not_load_experimental_workers(tmp_path: Path) -> None:
    from src.workers import load_worker

    config = tmp_path / "config"
    config.mkdir()
    (config / "model_registry.yaml").write_text(
        "release: null\nstatus: benchmarking\nworkers:\n  W1: {status: candidate_selection_pending}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No worker model release is approved"):
        load_worker("W1", tmp_path)
