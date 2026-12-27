"""Verify the threshold policy treats genuine spikes as a distinct control class."""

from math import log

import pytest

from src.workers.base import Case, Choice, Record
from training.retune_w7 import tune_w7, validate_w7
from training.worker_data import Example


def _example(name: str, fold: float, score: float, *, positive: bool = False, genuine: bool = False):
    row = Record(name, "orders", "synthetic", {})
    case = Case(row, "__anomaly_flag__", None, "flag_anomaly", (Choice(True, (0.0, 0.0, log(fold))),))
    return Example(case, "calibration", True if positive else None, positive, genuine), [score]


def test_w7_can_keep_injected_recall_without_flagging_a_high_score_genuine_spike() -> None:
    examples, scores = zip(
        _example("genuine", 7, 10, genuine=True),
        _example("injected", 40, 5, positive=True),
        _example("normal", 1, 1),
        strict=True,
    )
    plain = tune_w7(list(examples), list(scores), max_genuine_rate=0, min_anomaly_recall=1, allow_fold_gate=False)
    assert plain["genuine_flags"] == 0 and not plain["meets_recall_target"]
    tuned = tune_w7(list(examples), list(scores), max_genuine_rate=0, min_anomaly_recall=1, allow_fold_gate=True)
    metrics = validate_w7(list(examples), list(scores), tuned)
    assert metrics["genuine_flags"] == 0 and metrics["flag_recall"] == 1
    assert tuned["minimum_amount_fold"] is not None
    assert metrics["gated_pr_auc"] > metrics["pr_auc"]


def test_w7_calibration_requires_labelled_genuine_spikes() -> None:
    example, score = _example("injected", 12, 3, positive=True)
    with pytest.raises(ValueError, match="genuine spikes"):
        tune_w7([example], [score], max_genuine_rate=0.05, min_anomaly_recall=0.95, allow_fold_gate=True)


def test_w7_tuning_does_not_split_equal_score_cases() -> None:
    positive, score = _example("injected", 12, 3, positive=True)
    genuine, other_score = _example("genuine", 12, 3, genuine=True)
    result = tune_w7([positive, genuine], [score, other_score],
                     max_genuine_rate=0, min_anomaly_recall=1, allow_fold_gate=True)
    assert not result["meets_recall_target"] and result["genuine_flags"] == 0


def test_w7_can_require_independent_item_mismatch_and_abstains_without_it() -> None:
    examples, scores = zip(
        _example("corroborated", 12, 5, genuine=True),
        _example("injected", 12, 5, positive=True),
        _example("unknown", 12, 5),
        strict=True,
    )
    evidence = [False, True, None]
    policy = tune_w7(list(examples), list(scores), max_genuine_rate=0, min_anomaly_recall=1,
                     allow_fold_gate=True, item_mismatches=evidence)
    assert policy["require_item_ledger_mismatch"]
    result = validate_w7(list(examples), list(scores), policy, evidence)
    assert result["genuine_flags"] == result["false_positive"] == 0
    assert result["flag_recall"] == 1


def test_item_corroboration_uses_decimal_totals_and_rejects_duplicate_lines(tmp_path) -> None:
    from dataclasses import replace
    from training.retune_w7 import observed_item_mismatches

    directory = tmp_path / "scenarios" / "10pct" / "validation" / "data" / "site-1-orders"
    directory.mkdir(parents=True)
    (directory / "order_items.csv").write_text(
        "order_key,line_id,line_total\n"
        "matched,01,0.10\nmatched,02,0.20\n"
        "wrong,01,0.10\nwrong,02,0.20\n"
        "duplicate,01,0.10\nduplicate,01,0.20\n", encoding="utf-8"
    )
    examples = []
    for key, amount in [("matched", "0.30"), ("wrong", "0.33"), ("duplicate", "0.30"), ("missing", "9")]:
        original, _ = _example(key, 2, 1)
        row = Record(key, "orders", "site-1-orders/orders.csv",
                     {"order_key": key, "gross_amount": amount, "currency": "INR"})
        examples.append(replace(original, case=replace(original.case, row=row)))
    assert observed_item_mismatches(tmp_path, 10, "validation", examples) == [False, True, None, None]
    with pytest.raises(ValueError, match="only open train and validation"):
        observed_item_mismatches(tmp_path, 10, "test", examples)
