"""Train and compare Phase 3 candidates without publishing a release."""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from random import Random
from time import perf_counter
import tracemalloc
from typing import Any
import warnings
import yaml

import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest, RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, f1_score, log_loss, precision_recall_curve
from sklearn.neighbors import KNeighborsRegressor, LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, OneClassSVM
from threadpoolctl import threadpool_limits

from src.contracts import WorkerId
from src.detect import settings_digest, write_document
from src.profile import Settings
from src.workers import WORKERS, feature_hash
from src.workers.base import FrozenModel, Kind, Value, decision, preprocessing_digest
from training.real_inspections import OUTLET_POLICY, development_pairs
from training.real_pos import development_examples as pos_examples
from training.worker_data import Example, RATE, WorkerControls, worker_examples

SEED = 20260409
PRIMARY = {
    "W1": "mapping_macro_f1", "W2": "exact_conversion_accuracy",
    "W3": "normalized_mae", "W4": "repair_f1", "W5": "repair_f1",
    "W6": "repair_f1", "W7": "pr_auc", "W8": "top1_accuracy",
}
REPAIR_TOLERANCE = 10.0


@dataclass(frozen=True, slots=True)
class Spec:
    """A blueprint algorithm family and its single configuration."""

    family: str
    variant: str = ""


RANK = (Spec("logistic_regression"), Spec("random_forest"), Spec("gradient_boosting"))
SPECIFICATIONS: dict[WorkerId, tuple[Spec, ...]] = {
    "W1": RANK,
    "W2": (*RANK[:2], *(Spec("mlp", activation) for activation in ("relu", "tanh", "logistic"))),
    "W3": (Spec("knn_regression"), Spec("random_forest_regression"), Spec("hist_gradient_boosting")),
    "W4": (Spec("logistic_regression"), Spec("linear_svm"), Spec("random_forest")),
    "W5": RANK, "W6": RANK,
    "W7": (Spec("isolation_forest"), Spec("local_outlier_factor"), Spec("one_class_svm")),
    "W8": RANK,
}


def _estimator(spec: Spec, seed: int) -> Any:
    factories = {
        "logistic_regression": lambda: LogisticRegression(max_iter=250, class_weight="balanced", random_state=seed),
        "random_forest": lambda: RandomForestClassifier(n_estimators=40, max_depth=7, class_weight="balanced",
                                                        random_state=seed, n_jobs=1),
        "gradient_boosting": lambda: GradientBoostingClassifier(n_estimators=45, max_depth=2, random_state=seed),
        "linear_svm": lambda: LinearSVC(C=1, class_weight="balanced", random_state=seed, max_iter=2500),
        "mlp": lambda: MLPClassifier(hidden_layer_sizes=(32,), activation=spec.variant, random_state=seed,
                                    solver="adam", learning_rate_init=0.01, max_iter=1),
        "knn_regression": lambda: KNeighborsRegressor(n_neighbors=15),
        "random_forest_regression": lambda: RandomForestRegressor(n_estimators=40, max_depth=6,
                                                                 random_state=seed, n_jobs=1),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=15,
                                                                       early_stopping=False, random_state=seed),
        "isolation_forest": lambda: IsolationForest(n_estimators=50, max_samples=256, random_state=seed, n_jobs=1),
        "local_outlier_factor": lambda: LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1),
        "one_class_svm": lambda: OneClassSVM(nu=0.05, gamma="scale"),
    }
    return factories[spec.family]()


def _group_names(groups: set[str], seed: int, fraction: float | None = None) -> set[str]:
    by_source: dict[str, set[str]] = defaultdict(set)
    for group in groups:
        by_source[group.split(":", 1)[0]].add(group)
    reserved = set()
    for source, members in sorted(by_source.items()):
        if len(members) < 2:
            continue
        ordered = sorted(members)
        Random(f"calibration:{seed}:{source}").shuffle(ordered)
        if fraction is not None:
            size = min(len(members) - 1, max(1, round(fraction * len(members))))
        else:
            size = 2 if source == "synthetic" and len(members) >= 5 else max(1, len(members) // 5)
        reserved.update(ordered[:size])
    return reserved


def _groups(examples: list[Example], seed: int, fraction: float | None = None,
            synthetic_reserved: set[str] | None = None) -> tuple[list[Example], list[Example]]:
    reserved = _group_names({example.group for example in examples}, seed, fraction)
    if synthetic_reserved is not None:
        reserved = synthetic_reserved | {group for group in reserved if not group.startswith("synthetic:")}
    return ([example for example in examples if example.group not in reserved],
            [example for example in examples if example.group in reserved])


def _design(examples: list[Example], kind: Kind, *, seed: int,
            anomaly_max_rows: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for example in examples:
        choices = example.case.choices
        if not choices:
            continue
        if kind == "regression":
            if example.repair and example.truth is not None:
                X.append(choices[0].features)
                y.append(float(example.truth))
        elif kind == "anomaly":
            if not example.repair and not example.genuine:
                X.append(choices[0].features)
                y.append(0)
        else:
            for choice in choices:
                X.append(choice.features)
                y.append(int(example.truth is not None and choice.value == example.truth and choice.safe))
    if kind == "anomaly" and len(X) > anomaly_max_rows:
        selected = sorted(Random(seed).sample(range(len(X)), anomaly_max_rows))
        X, y = [X[index] for index in selected], [y[index] for index in selected]
    return np.asarray(X, dtype=float), np.asarray(y)


def _raw_classifier(estimator: Pipeline, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    p = np.clip(estimator.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit(spec: Spec, kind: Kind, fit_rows: list[Example], calibration: list[Example],
         seed: int, anomaly_max_rows: int = 1400) -> tuple[FrozenModel, dict[str, object]]:
    X, y = _design(fit_rows, kind, seed=seed, anomaly_max_rows=anomaly_max_rows)
    if len(X) < 20 or (kind == "rank" and len(np.unique(y)) != 2):
        raise ValueError("Insufficient labelled fitting rows")
    scaler = StandardScaler()
    estimator = _estimator(spec, seed)
    pipe = Pipeline([("scale", scaler), ("model", estimator)])
    X_cal, y_cal = _design(calibration, kind, seed=seed, anomaly_max_rows=anomaly_max_rows)
    epochs = None
    if spec.family == "mlp":
        if len(np.unique(y_cal)) != 2:
            raise ValueError("The held-out training groups lack both MLP classes")
        train = scaler.fit_transform(X)
        held = scaler.transform(X_cal)
        best_loss, best_model, last_improvement = float("inf"), None, 0
        for epoch in range(1, 81):
            estimator.partial_fit(train, y, classes=np.array([0, 1]))
            loss = log_loss(y_cal, estimator.predict_proba(held), labels=[0, 1])
            if loss + 0.0002 < best_loss:
                best_loss, best_model, last_improvement = loss, deepcopy(estimator), epoch
            if epoch - last_improvement >= 8:
                break
        pipe.set_params(model=best_model)
        epochs = last_improvement
    else:
        pipe.fit(X, y)
    platt = None
    if kind == "rank" and len(y_cal) >= 20 and len(np.unique(y_cal)) == 2:
        platt = LogisticRegression(random_state=seed).fit(_raw_classifier(pipe, X_cal).reshape(-1, 1), y_cal)
    return FrozenModel(kind, pipe, platt), {
        "fitting_feature_rows": len(X), "calibration_feature_rows": len(X_cal),
        "platt_calibrated": platt is not None, "mlp_best_epoch": epochs,
        "hyperparameters": pipe.named_steps["model"].get_params(),
    }


def _scores(model: FrozenModel | None, examples: list[Example], kind: Kind, median: float) -> list[list[float]]:
    if model is None:
        return [[median if kind == "regression" else choice.rule_score for choice in example.case.choices]
                for example in examples]
    matrix = [choice.features for item in examples for choice in item.case.choices]
    flat = iter(model.scores(matrix)) if matrix else iter(())
    return [[float(next(flat)) for _ in item.case.choices] for item in examples]


def _close(actual: Value | None, expected: Value | None, kind: Kind) -> bool:
    if kind == "regression" and actual is not None and expected is not None:
        return abs(float(actual) - float(expected)) <= REPAIR_TOLERANCE
    return actual == expected


def _metrics(
    examples: list[Example], scores: list[list[float]], worker: WorkerId, threshold: float, scale: float,
) -> dict[str, float | int | None]:
    kind = WORKERS[worker].kind
    predictions = [decision(example.case, kind, values, threshold)[0]
                   for example, values in zip(examples, scores, strict=True)]
    acted = [value is not None and value != example.case.old for example, value in zip(examples, predictions, strict=True)]
    positives = sum(example.repair for example in examples)
    true = sum(do and example.repair and _close(value, example.truth, kind)
               for example, value, do in zip(examples, predictions, acted, strict=True))
    issued = sum(acted)
    eligible_controls = len(examples) - positives
    changed_controls = sum(do and not example.repair for example, do in zip(examples, acted, strict=True))
    proposed_positive = sum(do and example.repair for example, do in zip(examples, acted, strict=True))
    repair_f1 = 2 * true / (issued + positives) if issued + positives else 0.0
    precision = true / issued if issued else None
    recall = true / positives if positives else None
    metrics = {
        "support": len(examples), "positive_support": positives, "control_support": eligible_controls,
        "proposals": issued, "true_positive": true, "false_positive": issued - true,
        "false_negative": positives - true, "repair_precision": precision, "repair_recall": recall,
        "repair_f1": repair_f1, "damage_rate": changed_controls / eligible_controls if eligible_controls else None,
        "coverage": proposed_positive / positives if positives else None,
        "decision_coverage": issued / len(examples) if examples else None,
        "candidate_coverage": (sum(bool(item.case.choices) for item in examples) / len(examples)) if examples else None,
    }
    if worker == "W1":
        truth = [str(item.truth or "__UNKNOWN__") for item in examples]
        predicted = [str(value or "__UNKNOWN__") for value in predictions]
        metrics["mapping_macro_f1"] = float(f1_score(truth, predicted, labels=sorted(set(truth)),
                                                    average="macro", zero_division=0))
    elif worker == "W2":
        metrics["exact_conversion_accuracy"] = sum(
            value == item.truth for item, value in zip(examples, predictions, strict=True)
        ) / len(examples)
        metrics["exact_conversion_recall"] = recall
    elif worker == "W3":
        errors = [abs(float(value) - float(item.truth))
                  for item, value in zip(examples, predictions, strict=True) if item.repair and value is not None]
        metrics["mae_minutes"] = float(np.mean(errors)) if errors else None
        metrics["normalized_mae"] = float(np.mean(errors) / scale) if errors else None
        metrics["tolerance_minutes"] = REPAIR_TOLERANCE
        metrics["damage_rate"] = 0.0
    elif worker == "W7":
        raw = [max(values, default=-1e6) for values in scores]
        truth = [item.repair for item in examples]
        curve_precision, curve_recall, _ = precision_recall_curve(truth, raw)
        metrics["pr_auc"] = float(auc(curve_recall, curve_precision))
        metrics["average_precision"] = float(average_precision_score(truth, raw))
        metrics["flag_precision"], metrics["flag_recall"], metrics["flag_f1"] = precision, recall, repair_f1
        metrics["repair_precision"] = metrics["repair_recall"] = metrics["repair_f1"] = None
        metrics["genuine_flags"] = sum(do and item.genuine for item, do in zip(examples, acted, strict=True))
        metrics["genuine_support"] = sum(item.genuine for item in examples)
        metrics["damage_rate"] = 0.0
    elif worker == "W8":
        correct = 0
        for item, values in zip(examples, scores, strict=True):
            if not item.repair or not values:
                continue
            best = max(values)
            if values.count(best) == 1 and item.case.choices[values.index(best)].value == item.truth:
                correct += 1
        metrics["top1_accuracy"] = correct / positives if positives else None
    return metrics


def _tune(calibration: list[Example], scores: list[list[float]], worker: WorkerId, scale: float) -> float:
    if worker == "W3":
        errors = [abs(values[0] - float(item.truth)) for item, values in zip(calibration, scores, strict=True)
                  if values and item.repair and item.truth is not None]
        return float(np.quantile(errors, 0.9)) if errors else 31.0
    if worker == "W7":
        observed = [values[0] for values in scores if values]
        grid = np.unique(np.quantile(observed, np.linspace(0.2, 0.995, 35))) if observed else [0.5]
    else:
        grid = np.linspace(0.10, 0.95, 35)
    best = (-1.0, -1.0, -1.0, float(grid[0]))
    for threshold in grid:
        measures = _metrics(calibration, scores, worker, float(threshold), scale)
        precision = measures["flag_precision"] if worker == "W7" else measures["repair_precision"]
        key = "flag_f1" if worker == "W7" else PRIMARY[worker]
        # W8 ranks independently of its threshold. Tune its selective proposed repairs.
        metric = measures["repair_f1" if worker == "W8" else key] or 0.0
        if worker in {"W5", "W6"} and (precision or 0.0) < 0.95:
            metric -= 1
        candidate = (float(metric), float(precision or 0.0), float(measures["coverage"] or 0.0), float(threshold))
        best = max(best, candidate)
    return best[-1]


def _run(
    spec: Spec, worker: WorkerId, fit_rows: list[Example], calibration: list[Example],
    validation: list[Example], scale: float, median: float, seed: int, anomaly_max_rows: int = 1400,
) -> tuple[dict[str, Any], FrozenModel | None]:
    model = None
    details: dict[str, object] = {}
    kind = WORKERS[worker].kind
    started = perf_counter()
    tracemalloc.start()
    try:
        if spec.family == "rules":
            if worker == "W3":
                threshold = _tune(calibration, _scores(None, calibration, kind, median), worker, scale)
            else:
                threshold = 0.5
        else:
            model, details = _fit(spec, kind, fit_rows, calibration, seed, anomaly_max_rows)
            threshold = _tune(calibration, _scores(model, calibration, kind, median), worker, scale)
        training_time = perf_counter() - started
        validation_times = []
        for _ in range(5):
            phase = perf_counter()
            scores = _scores(model, validation, kind, median)
            for item, values in zip(validation, scores, strict=True):
                decision(item.case, kind, values, threshold)
            validation_times.append(perf_counter() - phase)
        metrics = _metrics(validation, scores, worker, threshold, scale)
        source_metrics = {}
        if worker in {"W2", "W5", "W6"}:
            for source in ("synthetic", "uci", "chicago", "kaggle-bread-basket-v1"):
                pairs = [(example, values) for example, values in zip(validation, scores, strict=True)
                         if example.group.startswith(source + ":")]
                if pairs:
                    source_metrics[source] = _metrics([pair[0] for pair in pairs], [pair[1] for pair in pairs],
                                                      worker, threshold, scale)
        _, peak = tracemalloc.get_traced_memory()
        return {
            "family": spec.family, "variant": spec.variant or None, "status": "measured",
            "primary_metric": PRIMARY[worker], "primary_value": metrics[PRIMARY[worker]], "threshold": threshold,
            "fit_and_threshold_seconds": training_time, "validation_seconds": float(np.median(validation_times)),
            "peak_traced_bytes": peak, "metrics": metrics, "metrics_by_dataset": source_metrics, **details,
        }, model
    except ValueError as exc:
        _, peak = tracemalloc.get_traced_memory()
        return {"family": spec.family, "variant": spec.variant or None, "status": "insufficient",
                "reason": str(exc), "elapsed_seconds": perf_counter() - started, "peak_traced_bytes": peak}, None
    finally:
        tracemalloc.stop()


def _select(worker: WorkerId, rows: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any]]:
    eligible = [index for index, row in enumerate(rows)
                if row["status"] == "measured" and row["primary_value"] is not None]
    if not eligible:
        return None, {"reason": "No candidate produced a measured primary score"}
    gate = [index for index in eligible if (rows[index]["metrics"]["repair_precision"] or 0.0) >= 0.95]
    gated = worker in {"W5", "W6"}
    if gated and gate:
        eligible = gate
    if gated and not gate:
        best_precision = max(rows[index]["metrics"]["repair_precision"] or 0.0 for index in eligible)
        eligible = [index for index in eligible
                    if (rows[index]["metrics"]["repair_precision"] or 0.0) == best_precision]
    direction = -1 if worker == "W3" else 1
    best = max(direction * rows[index]["primary_value"] for index in eligible)
    tied = [index for index in eligible if best - direction * rows[index]["primary_value"] <= 0.010000001]
    # A millisecond resolution avoids breaking ties on sub-millisecond noise.
    winner = min(tied, key=lambda i: (round(rows[i]["validation_seconds"] * 1000),
                                     round(rows[i]["peak_traced_bytes"] / 1024), i))
    return winner, {
        "within_0_01": [f"{rows[index]['family']}:{rows[index]['variant'] or '-'}" for index in tied],
        "tie_break": "median validation runtime (milliseconds), traced peak (KiB), then blueprint order",
        "precision_gate_passed": bool(gate) if gated else None,
    }


@dataclass(slots=True)
class Development:
    """Resolved worker cases, source provenance, and disjoint partitions."""

    cases: dict[WorkerId, tuple[list[Example], list[Example], list[Example]]]
    train_hashes: dict[str, str]
    validation_hashes: dict[str, str]
    source_counts: dict[str, object]
    controls: WorkerControls


def prepare_development(synthetic: Path, uci: Path, seed: int, settings: Settings,
                        scale_config: dict | None = None) -> Development:
    """Prepare training and validation without opening either final test set."""

    controls = WorkerControls(**scale_config["worker_controls"]) if scale_config else WorkerControls()
    train, train_hashes = worker_examples(synthetic, uci, "train", seed, settings, controls)
    validation, validation_hashes = worker_examples(synthetic, uci, "validation", seed, settings, controls)
    reserved = None
    fraction = None
    source_counts: dict[str, object] = {}
    if scale_config:
        import csv

        fraction = scale_config["synthetic"]["calibration_group_fraction"]
        metadata = json.loads((synthetic / "summary.json").read_text(encoding="utf-8"))
        train_groups = {f"synthetic:{group}" for group in metadata["groups"]["train"]}
        reserved = _group_names(train_groups, seed, fraction)
        synthetic_rows: dict[str, dict[str, int]] = {"fit": defaultdict(int), "calibration": defaultdict(int)}
        for file in sorted((synthetic / "clean" / "train").glob("*/*.csv")):
            group = f"synthetic:{'-'.join(file.parent.name.split('-')[:2])}"
            if group not in train_groups:
                raise ValueError(f"Unexpected source group in synthetic training: {group}")
            partition = "calibration" if group in reserved else "fit"
            table = "order_exports" if file.parent.name.endswith("-order-export") else file.stem
            with file.open(encoding="utf-8", newline="") as handle:
                rows = csv.reader(handle)
                next(rows)
                synthetic_rows[partition][table] += sum(1 for _ in rows)
        synthetic_fit_count = sum(synthetic_rows["fit"].values())
        if synthetic_fit_count < scale_config["synthetic"]["minimum_fit_rows"]:
            raise ValueError(f"Only {synthetic_fit_count} synthetic fitting source rows")
        source_counts["synthetic_clean_source_rows"] = {
            part: {"rows": sum(tables.values()), "by_table": dict(tables)}
            for part, tables in synthetic_rows.items()
        }
        source_counts["synthetic_clean_source_rows"]["validation"] = {
            "rows": sum(metadata["clean_rows"]["validation"].values()),
            "by_table": metadata["clean_rows"]["validation"],
        }
    cases = {}
    for worker in WORKERS:
        fitting, calibration = _groups(train[worker], seed, fraction, reserved)
        cases[worker] = (fitting, calibration, validation[worker])
    if scale_config:
        real = scale_config["real"]
        real_root = Path(real["output"])
        real_summary = json.loads((real_root / "summary.json").read_text(encoding="utf-8"))
        if real_summary["source_sha256"] != real["source_sha256"]:
            raise ValueError("Chicago split provenance does not match the configured source snapshot")
        details = {}
        for partition, examples in zip(("fit", "calibration", "validation"), cases["W6"], strict=True):
            path = real_root / f"{partition}.csv"
            pairs, counts = development_pairs(path, real["max_positive_pairs_per_identity"])
            worker = WORKERS["W6"](settings)
            for group, row, reference, same_license in pairs:
                case = worker.case(row, "outlet_name", OUTLET_POLICY, peers=((reference, OUTLET_POLICY),))
                if case is None:
                    raise ValueError("Unaddressable Chicago outlet pair")
                examples.append(Example(case, group, reference.id if same_license else None, same_license))
            details[partition] = counts
            dictionary = validation_hashes if partition == "validation" else train_hashes
            with path.open("rb") as handle:
                dictionary[f"chicago/{partition}.csv"] = file_digest(handle, "sha256").hexdigest()
        if details["fit"]["input_rows"] < real["minimum_fit_rows"]:
            raise ValueError("Chicago source does not meet the configured fitting row budget")
        source_counts["chicago_inspections"] = details
        if pos := scale_config.get("pos"):
            root = Path(pos["output"])
            metadata = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            if metadata["source_sha256"] != pos["source_sha256"]:
                raise ValueError("POS split provenance does not match the configured source snapshot")
            details = {}
            format_worker, duplicate_worker = WORKERS["W2"](settings), WORKERS["W5"](settings)
            for index, part in enumerate(("fit", "calibration", "validation")):
                path = root / f"{part}.csv"
                examples, details[part] = pos_examples(path, format_worker, duplicate_worker)
                if set(examples) != set(pos["permitted_worker_data"]):
                    raise ValueError("Unexpected POS worker scope")
                for worker, worker_cases in examples.items():
                    cases[worker][index].extend(worker_cases)
                hashes = validation_hashes if part == "validation" else train_hashes
                with path.open("rb") as handle:
                    hashes[f"bread-basket/{part}.csv"] = file_digest(handle, "sha256").hexdigest()
            source_counts["bread_basket_pos"] = details
    return Development(cases, train_hashes, validation_hashes, source_counts, controls)


def fitting_design_count(development: Development, seed: int) -> int:
    """Count fitting observations after each worker's eligibility rules and caps."""

    return sum(
        len(_design(fitting, WORKERS[worker].kind, seed=seed,
                    anomaly_max_rows=development.controls.anomaly_fit_max_rows)[0])
        for worker, (fitting, _, _) in development.cases.items()
    )


def benchmark_workers(synthetic: Path, uci: Path, output: Path, seed: int,
                      scale_config: dict | None = None) -> dict[str, object]:
    """Train and compare candidates while leaving the runtime registry alone."""

    if any(output.resolve().is_relative_to(root.resolve()) for root in (synthetic, uci)):
        raise ValueError("The benchmark output must be separate from the input datasets")
    started = perf_counter()
    settings = Settings.load()
    development = prepare_development(synthetic, uci, seed, settings, scale_config)
    preparation_seconds = perf_counter() - started
    observed = fitting_design_count(development, seed)
    print(f"Prepared {observed:,} fitting feature rows in {preparation_seconds:.2f} seconds", flush=True)
    if scale_config:
        target = scale_config["minimum_fit_design_rows"]
        if observed < target:
            raise ValueError(f"The configured 400k benchmark requires {target:,} fitting feature rows; "
                             f"the datasets supply {observed:,}. Run training.capacity for the worker breakdown.")
    train_hashes, validation_hashes = development.train_hashes, development.validation_hashes
    report: dict[str, Any] = {"seed": seed, "corruption_percent": RATE,
                              "status": "provisional_benchmark", "configuration_sha256": settings_digest(settings),
                              "python": platform.python_version(), "platform": platform.machine(),
                              "validation_sources": validation_hashes, "source_counts": development.source_counts,
                              "fitting_feature_rows_total": observed, "preparation_seconds": preparation_seconds,
                              "fit_design_target": scale_config["minimum_fit_design_rows"] if scale_config else None,
                              "workers": {}}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for worker, specs in SPECIFICATIONS.items():
            worker_started = perf_counter()
            fitting, calibration, validation = development.cases[worker]
            known = [float(item.truth) for item in fitting if worker == "W3" and item.repair and item.truth is not None]
            median = float(np.median(known)) if known else 0.0
            scale = max(1.0, float(np.quantile(known, 0.75) - np.quantile(known, 0.25))) if known else 1.0
            baseline, _ = _run(Spec("rules"), worker, fitting, calibration, validation, scale, median, seed)
            train_data = {
                "files": train_hashes,
                "seed": seed,
                "fitting": [(item.group, item.case.row.id, item.truth, [option.features for option in item.case.choices])
                            for item in fitting],
                "calibration": [(item.group, item.case.row.id, item.truth) for item in calibration],
            }
            train_digest = sha256(json.dumps(train_data, sort_keys=True).encode()).hexdigest()
            worker_feature_digest = feature_hash(worker)
            runs = []
            for spec in specs:
                print(f"{worker} {spec.family} {spec.variant}".rstrip(), flush=True)
                result, model = _run(spec, worker, fitting, calibration, validation, scale, median, seed,
                                     development.controls.anomaly_fit_max_rows)
                if model is not None:
                    candidate_path = Path("experiments") / "slm-candidates" / (
                        f"{worker.lower()}-{spec.family}{'-' + spec.variant if spec.variant else ''}.joblib"
                    )
                    (output / candidate_path).parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(model, output / candidate_path, compress=3)
                    result.update({
                        "candidate_artifact": candidate_path.as_posix(),
                        "artifact_sha256": sha256((output / candidate_path).read_bytes()).hexdigest(),
                        "preprocessing_sha256": preprocessing_digest(model),
                    })
                runs.append(result)
            provisional_best, selection = _select(worker, runs)
            report["workers"][worker] = {
                "baseline": baseline, "candidates": runs, "provisional_best_index": provisional_best,
                "selection": selection, "training_data_sha256": train_digest,
                "feature_sha256": worker_feature_digest,
                "wall_seconds": perf_counter() - worker_started,
                "fitting_cases": len(fitting), "calibration_cases": len(calibration),
                "calibration_scored_cases": sum(bool(item.case.choices) for item in calibration),
                "fitting_groups": len({item.group for item in fitting}),
                "calibration_groups": len({item.group for item in calibration}),
                "validation_groups": len({item.group for item in validation}),
                "validation_counts_by_dataset": {
                    source: sum(item.group.startswith(source + ":") for item in validation)
                    for source in ("synthetic", "uci", "chicago", "kaggle-bread-basket-v1")
                },
            }
    report["total_wall_seconds"] = perf_counter() - started
    write_document(output / "experiments" / "phase3-workers.json", report)
    return report


def main() -> None:
    """Benchmark Phase 3 development candidates without promoting any model."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument("--uci", type=Path, default=Path("data/development/uci-restaurant-232"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scale-config", type=Path)
    args = parser.parse_args()
    scale = yaml.safe_load(args.scale_config.read_text(encoding="utf-8")) if args.scale_config else None
    synthetic = args.synthetic or Path(scale["synthetic"]["output"] if scale else "data/synthetic")
    seed = args.seed if args.seed is not None else scale["seed"] if scale else SEED
    benchmark_workers(synthetic, args.uci, args.output, seed, scale)


if __name__ == "__main__":
    main()
