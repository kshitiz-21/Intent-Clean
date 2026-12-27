"""Tune experimental W7 policies and revalidate saved worker candidates."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from src.detect import settings_digest, write_document
from src.profile import Settings
from src.workers import WORKERS, feature_hash
from src.workers.base import FrozenModel
from training.freeze import _metrics, _scores, _select, prepare_development
from training.features import _local, _partition, _partition_directory
from training.worker_data import Example

# W7's existing third feature is log((1 + amount) / (1 + cohort median)).
LOG_FOLD_FEATURE = 2
FOLD_FLOORS = (None, 2, 3, 5, 8, 12, 16, 24, 32)


def _vectors(examples: list[Example], scores: list[list[float]]) -> tuple[np.ndarray, ...]:
    return (
        np.array([values[0] if values else -np.inf for values in scores], dtype=float),
        np.array([item.case.choices[0].features[LOG_FOLD_FEATURE] if item.case.choices else -np.inf
                  for item in examples], dtype=float),
        np.array([item.repair for item in examples], dtype=bool),
        np.array([item.genuine for item in examples], dtype=bool),
    )


def _gate(folds: np.ndarray, floor: float | None) -> np.ndarray:
    return np.ones(len(folds), dtype=bool) if floor is None else folds >= math.log(floor)


def tune_w7(examples: list[Example], scores: list[list[float]], *, max_genuine_rate: float,
            min_anomaly_recall: float, allow_fold_gate: bool,
            item_mismatches: list[bool | None] | None = None) -> dict[str, Any]:
    """Search exact tied score cutoffs on held-out training groups only."""

    score, folds, positives, genuine = _vectors(examples, scores)
    n_positive, n_genuine = int(positives.sum()), int(genuine.sum())
    if not n_positive or not n_genuine:
        raise ValueError("W7 calibration requires labelled injected and genuine spikes")
    valid = np.isfinite(score)
    sentinel = float(np.nextafter(score[valid].max(), np.inf)) if valid.any() else 0.0
    best_key = None
    best = {}
    mismatch = _mismatch_vector(item_mismatches, len(examples))
    floors = FOLD_FLOORS if allow_fold_gate else (None,)
    guards = ((floor, False) for floor in floors) if item_mismatches is None else (
        (floor, require_mismatch) for floor in floors for require_mismatch in (False, True)
    )
    for floor, require_mismatch in guards:
        support = mismatch if require_mismatch else np.ones(len(examples), dtype=bool)
        eligible = np.flatnonzero(valid & _gate(folds, floor) & support)
        ordered = eligible[np.argsort(-score[eligible], kind="stable")]
        ends = np.flatnonzero(np.r_[score[ordered][:-1] != score[ordered][1:], True]) if ordered.size else []
        tp = np.cumsum(positives[ordered])
        gp = np.cumsum(genuine[ordered])
        operating_points = [(sentinel, 0, 0, 0)]
        operating_points.extend((float(score[ordered[index]]), int(index) + 1, int(tp[index]), int(gp[index]))
                                for index in ends)
        for threshold, issued, correct, genuine_flags in operating_points:
            recall = correct / n_positive
            precision = correct / issued if issued else 0.0
            genuine_rate = genuine_flags / n_genuine
            if genuine_rate > max_genuine_rate:
                continue
            f1 = 2 * correct / (issued + n_positive)
            # Prefer adequate recall, then flag F1. An equivalent score-only policy wins.
            key = (recall >= min_anomaly_recall, f1, -genuine_flags, precision, not require_mismatch,
                   floor is None, -(floor or 0),
                   threshold)
            if best_key is None or key > best_key:
                best_key = key
                best = {"threshold": threshold, "minimum_amount_fold": floor,
                        "require_item_ledger_mismatch": require_mismatch, "flag_f1": f1,
                        "flag_precision": precision, "flag_recall": recall, "genuine_flags": genuine_flags,
                        "genuine_support": n_genuine, "genuine_flag_rate": genuine_rate,
                        "positive_support": n_positive, "meets_recall_target": recall >= min_anomaly_recall}
    return best


def _mismatch_vector(mismatches: list[bool | None] | None, size: int) -> np.ndarray:
    if mismatches is None:
        return np.zeros(size, dtype=bool)
    if len(mismatches) != size:
        raise ValueError("W7 ledger evidence length differs from its evaluation cases")
    return np.asarray([item is True for item in mismatches], dtype=bool)


def validate_w7(examples: list[Example], scores: list[list[float]], policy: dict[str, Any],
                item_mismatches: list[bool | None] | None = None) -> dict[str, Any]:
    """Evaluate an already-selected operating policy without modifying model scores."""

    _, folds, _, _ = _vectors(examples, scores)
    keep = _gate(folds, policy["minimum_amount_fold"])
    require_mismatch = policy["require_item_ledger_mismatch"]
    if require_mismatch:
        keep &= _mismatch_vector(item_mismatches, len(examples))
    # Keep one score per existing candidate while forcing gated candidates below the threshold.
    below = min(-1e6, policy["threshold"] - 1, min((values[0] for values in scores if values), default=0) - 1)
    gated = [values if allowed or not values else [below] for values, allowed in zip(scores, keep, strict=True)]
    results = _metrics(examples, gated, "W7", policy["threshold"], 1.0)
    if policy["minimum_amount_fold"] is None and not require_mismatch:
        raw_pr_auc = results["pr_auc"]
    else:
        raw_pr_auc = _metrics(examples, scores, "W7", policy["threshold"], 1.0)["pr_auc"]
    results["gated_pr_auc"] = results["pr_auc"]
    results["pr_auc"] = raw_pr_auc
    results["genuine_flag_rate"] = results["genuine_flags"] / results["genuine_support"]
    return results


def observed_item_mismatches(root: Path, rate: int, partition: str,
                             examples: list[Example]) -> list[bool | None]:
    """Corroborate gross only on synthetic sources with declared complete item census."""

    _partition(partition)
    data = _partition_directory(root, "scenarios", f"{rate:02d}pct", partition, "data")
    receipts: dict[str, set[str]] = defaultdict(set)
    amounts: dict[str, Decimal | None] = {}
    selected_by_source: dict[str, set[str]] = defaultdict(set)
    for example in examples:
        row = example.case.row
        parts = Path(row.source).parts
        if len(parts) == 2 and parts[0].endswith("-orders") and parts[1] == "orders.csv" and row.values.get("order_key"):
            selected_by_source[parts[0]].add(row.values["order_key"])
    for directory, selected in sorted(selected_by_source.items()):
        ledger = _local(_partition_directory(data, directory) / "order_items.csv")
        if not ledger.is_file():
            continue
        with ledger.open(encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle, strict=True):
                key = item["order_key"]
                if key not in selected:
                    continue
                line_id = item["line_id"]
                if not line_id or line_id in receipts[key]:
                    amounts[key] = None
                    continue
                receipts[key].add(line_id)
                try:
                    amount = Decimal(item["line_total"])
                except InvalidOperation:
                    amounts[key] = None
                    continue
                prior = amounts.get(key, Decimal(0))
                amounts[key] = prior + amount if prior is not None and amount.is_finite() else None
    mismatches = []
    for example in examples:
        row = example.case.row
        item_total = amounts.get(row.values.get("order_key", ""))
        verdict = None
        if item_total is not None and row.values.get("currency") == "INR":
            try:
                gross = Decimal(row.values.get("gross_amount", ""))
                if gross.is_finite():
                    verdict = abs(gross - item_total) > Decimal("0.01")
            except InvalidOperation:
                pass
        mismatches.append(verdict)
    return mismatches


def _load_candidate(run_root: Path, candidate: dict[str, Any]) -> FrozenModel:
    directory = (run_root / "experiments" / "slm-candidates").resolve()
    path = run_root / candidate["candidate_artifact"]
    if path.is_symlink() or path.resolve().parent != directory:
        raise ValueError("Candidate must be under the approved local experiment directory")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != candidate["artifact_sha256"]:
        raise ValueError("Candidate artifact differs from its benchmark digest")
    model = joblib.load(BytesIO(raw))
    if not isinstance(model, FrozenModel):
        raise ValueError("Expected a saved experimental worker model")
    return model


def rerun(scale: dict, uci: Path, run_root: Path, max_genuine_rate: float,
          min_anomaly_recall: float) -> dict[str, Any]:
    """Reuse experimental fits and remeasure every candidate on the development split."""

    if not 0 <= max_genuine_rate < 1 or not 0 < min_anomaly_recall <= 1:
        raise ValueError("W7 targets must be valid proportions")
    started = perf_counter()
    previous = json.loads((run_root / "experiments" / "phase3-workers.json").read_text(encoding="utf-8"))
    settings = Settings.load()
    if previous["seed"] != scale["seed"] or previous["configuration_sha256"] != settings_digest(settings):
        raise ValueError("Configuration differs from the original experiment")
    development = prepare_development(Path(scale["synthetic"]["output"]), uci, scale["seed"], settings, scale)
    if development.validation_hashes != previous["validation_sources"]:
        raise ValueError("Validation inputs differ from the original experiment")
    preparation = perf_counter() - started
    report: dict[str, Any] = {"fitting_feature_rows": previous["fitting_feature_rows_total"],
                              "preparation_seconds": preparation, "models_refit": False,
                              "max_calibration_genuine_flag_rate": max_genuine_rate,
                              "min_calibration_anomaly_recall": min_anomaly_recall,
                              "workers": {}}
    with threadpool_limits(limits=1):
        for worker, original in previous["workers"].items():
            if feature_hash(worker) != original["feature_sha256"]:
                raise ValueError(f"{worker} features differ from the candidate experiment")
            fitting, calibration, validation = development.cases[worker]
            calibration_ledger = validation_ledger = None
            if worker == "W7":
                training_signature = {
                    "files": development.train_hashes, "seed": scale["seed"],
                    "fitting": [(item.group, item.case.row.id, item.truth, [choice.features for choice in item.case.choices])
                                for item in fitting],
                    "calibration": [(item.group, item.case.row.id, item.truth) for item in calibration],
                }
                if sha256(json.dumps(training_signature, sort_keys=True).encode()).hexdigest() != original["training_data_sha256"]:
                    raise ValueError("W7 fitting and calibration partitions differ from the original experiment")
                if scale["synthetic"].get("w7_complete_item_ledger"):
                    root = Path(scale["synthetic"]["output"])
                    calibration_ledger = observed_item_mismatches(root, previous["corruption_percent"], "train", calibration)
                    validation_ledger = observed_item_mismatches(root, previous["corruption_percent"], "validation", validation)
            kind = WORKERS[worker].kind
            known = [float(item.truth) for item in fitting if worker == "W3" and item.repair and item.truth is not None]
            median = float(np.median(known)) if known else 0.0
            scale_value = max(1.0, float(np.quantile(known, 0.75) - np.quantile(known, 0.25))) if known else 1.0
            baseline, runs = None, []
            for candidate in [original["baseline"], *original["candidates"]]:
                if candidate["status"] != "measured":
                    continue
                is_baseline = candidate["family"] == "rules"
                model = None if is_baseline else _load_candidate(run_root, candidate)
                start = perf_counter()
                scores = _scores(model, validation, kind, median)
                metrics = _metrics(validation, scores, worker, candidate["threshold"], scale_value)
                elapsed = perf_counter() - start
                row = {"family": candidate["family"], "variant": candidate["variant"], "status": "measured",
                       "threshold": candidate["threshold"], "primary_metric": candidate["primary_metric"],
                       "primary_value": metrics[candidate["primary_metric"]], "metrics": metrics,
                       "validation_seconds": candidate["validation_seconds"], "rerun_seconds": elapsed,
                       "peak_traced_bytes": candidate["peak_traced_bytes"]}
                if worker == "W7":
                    cal_scores = _scores(model, calibration, kind, median)
                    plain = tune_w7(calibration, cal_scores, max_genuine_rate=max_genuine_rate,
                                    min_anomaly_recall=min_anomaly_recall, allow_fold_gate=False)
                    score_and_fold = tune_w7(calibration, cal_scores, max_genuine_rate=max_genuine_rate,
                                              min_anomaly_recall=min_anomaly_recall, allow_fold_gate=True)
                    tuned = tune_w7(calibration, cal_scores, max_genuine_rate=max_genuine_rate,
                                    min_anomaly_recall=min_anomaly_recall, allow_fold_gate=True,
                                    item_mismatches=calibration_ledger)
                    row.update({"threshold_only_policy": plain,
                                "threshold_only_validation": validate_w7(validation, scores, plain),
                                "score_and_fold_policy": score_and_fold,
                                "score_and_fold_validation": validate_w7(validation, scores, score_and_fold),
                                "tuned_policy": tuned,
                                "tuned_validation": validate_w7(validation, scores, tuned, validation_ledger)})
                if is_baseline:
                    baseline = row
                else:
                    runs.append(row)
            winner, selection = _select(worker, runs)
            if worker == "W7":
                passing = [i for i, row in enumerate(runs)
                           if row["tuned_policy"]["meets_recall_target"]
                           and row["tuned_validation"]["genuine_flag_rate"] <= max_genuine_rate
                           and row["tuned_validation"]["flag_recall"] >= min_anomaly_recall]
                winner = max(passing, key=lambda i: (runs[i]["tuned_validation"]["flag_f1"],
                                                     -runs[i]["tuned_validation"]["genuine_flags"],
                                                     runs[i]["tuned_validation"]["pr_auc"],
                                                     -runs[i]["validation_seconds"]), default=None)
                selection = {"meets_validation_targets": [runs[i]["family"] for i in passing],
                             "rule": "Require both operating targets, then prioritize flag F1, genuine flags, raw PR-AUC and runtime"}
            report["workers"][worker] = {"baseline": baseline, "candidates": runs,
                                         "recommended_index": winner, "selection": selection}
            if worker == "W7" and validation_ledger is not None:
                report["workers"][worker]["item_ledger_validation"] = {
                    "verified_mismatches": sum(item is True for item in validation_ledger),
                    "corroborated_amounts": sum(item is False for item in validation_ledger),
                    "unavailable": sum(item is None for item in validation_ledger),
                    "genuine_spikes_corroborated": sum(example.genuine and item is False for example, item
                                                       in zip(validation, validation_ledger, strict=True)),
                }
            print(f"{worker}: {runs[winner]['family'] if winner is not None else 'no candidate meets targets'}", flush=True)
    report["wall_seconds"] = perf_counter() - started
    return report


def main() -> None:
    """Write an experimental policy report without changing the active registry."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/training_pos_400k.yaml"))
    parser.add_argument("--uci", type=Path, default=Path("data/development/uci-restaurant-232"))
    parser.add_argument("--run-root", type=Path, default=Path("data/phase3/pos-400k"))
    parser.add_argument("--output", type=Path, default=Path("experiments/phase3-pos-w7-tuned.json"))
    parser.add_argument("--max-genuine-flag-rate", type=float, default=0.05)
    parser.add_argument("--min-anomaly-recall", type=float, default=0.95)
    args = parser.parse_args()
    if args.output.resolve() == Path("config/model_registry.yaml").resolve():
        parser.error("Write validation results separately from the runtime model registry")
    scale = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = rerun(scale, args.uci, args.run_root, args.max_genuine_flag_rate, args.min_anomaly_recall)
    write_document(args.output, report)


if __name__ == "__main__":
    main()
