"""Fit and evaluate standalone missing-value estimates on masked restaurant sales."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random
from statistics import median

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

COLUMNS = ("Order ID", "Customer ID", "Category", "Item", "Price", "Quantity", "Order Total",
           "Order Date", "Payment Method")
TARGETS = ("Price", "Quantity", "Item")
MASKS = {"price_only": ("Price",), "quantity_only": ("Quantity",), "item_only": ("Item",),
         "price_and_item": ("Price", "Item"), "all_transaction_values": (*TARGETS, "Order Total")}
SEED = 20260420
METHODS = ("random_forest", "gradient_boosting", "linear_or_logistic")
BASELINES = ("exact_arithmetic", "median_or_mode", "item_price_lookup")
SOURCE = Path("restaurant_sales_data.csv")
OUTPUT = Path("data/external/restaurant_sales/experiment")
REPORT = Path("experiments/w3-restaurant-missing.json")
REGISTRY = Path("config/model_registry.yaml")
Value = str | float


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def read_source(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]], str]:
    payload = path.read_bytes()
    reader = csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""))
    columns = tuple(reader.fieldnames or ())
    if columns != COLUMNS:
        raise ValueError(f"Unexpected columns: {columns}")
    rows = []
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Unexpected CSV column count")
        rows.append({key: value.strip() for key, value in row.items()})
    return columns, rows, sha256(payload).hexdigest()


def positive_number(text: str) -> Decimal | None:
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return number if number.is_finite() and number > 0 else None


def profile(columns, rows, source_hash) -> dict:
    """Count missingness, duplicate orders and exact decimal reconciliation."""

    missing = {name: sum(not row[name] for row in rows) for name in columns}
    ids = Counter(row["Order ID"] for row in rows)
    unique_rows = {tuple(row[name] for name in columns) for row in rows}
    exact = mismatch = invalid = 0
    fields = ("Price", "Quantity", "Order Total")
    for row in rows:
        if not all(row[name] for name in fields):
            continue
        price, quantity, total = (positive_number(row[name]) for name in fields)
        if price is None or quantity is None or total is None or quantity != quantity.to_integral_value():
            invalid += 1
        elif total == price * quantity:
            exact += 1
        else:
            mismatch += 1
    relevant = (*TARGETS, "Order Total")
    patterns = Counter(tuple(name for name in relevant if not row[name]) for row in rows)
    return {"columns": columns, "rows": len(rows), "missing": missing, "duplicate_rows": len(rows) - len(unique_rows),
            "duplicate_order_ids": sum(count - 1 for key, count in ids.items() if key),
            "arithmetic": {"complete": exact + mismatch + invalid, "exact": exact,
                           "mismatch": mismatch, "invalid": invalid},
            "natural_masks": {" + ".join(mask) or "complete": count for mask, count in sorted(patterns.items())},
            "source_sha256": source_hash}


def assigned_orders(rows, seed: int) -> dict[str, str]:
    """Lock complete Order ID groups into train, validation or test."""

    orders = sorted({row["Order ID"] for row in rows})
    if not orders or not orders[0]:
        raise ValueError("Split requires nonblank Order IDs")
    Random(seed).shuffle(orders)
    train, train_val = round(.60 * len(orders)), round(.80 * len(orders))
    return {key: ("train" if i < train else "validation" if i < train_val else "test")
            for i, key in enumerate(orders)}


@dataclass(frozen=True)
class Case:
    """Visible copy and independent observed truth for one target."""

    visible: dict[str, str]
    features: dict[str, str | float]
    truth: Value


def make_case(row: dict[str, str], mask: tuple[str, ...], target: str) -> Case | None:
    """Hide all requested values before reading any input to feature generation."""

    if target not in TARGETS or target not in mask or not all(row[name] for name in mask):
        return None
    truth: Value = row[target]
    if target != "Item":
        value = positive_number(row[target])
        if value is None or (target == "Quantity" and value != value.to_integral_value()):
            return None
        truth = float(value)
    visible = {name: value for name, value in row.items() if name not in mask}
    try:
        day = date.fromisoformat(visible["Order Date"])
    except (ValueError, KeyError):
        return None
    inputs: dict[str, str | float] = {"weekday": str(day.weekday()), "month": str(day.month)}
    if target == "Item":
        # Exclude taxonomy and list price because either could have been generated from Item.
        if not visible.get("Payment Method"):
            return None
        inputs["payment"] = visible["Payment Method"]
    else:
        if not visible.get("Category"):
            return None
        inputs["category"] = visible["Category"]
        if "Item" not in mask:
            if not visible.get("Item"):
                return None
            inputs["item"] = visible["Item"]
    other = "Price" if target == "Quantity" else "Quantity"
    if other not in mask and (target != "Item" or other == "Quantity"):
        number = positive_number(visible.get(other, ""))
        if number is None:
            return None
        inputs[other.lower()] = float(number)
    return Case(visible, inputs, truth)


def exact_arithmetic(case: Case, target: str) -> float | None:
    """Invert the documented formula as a separate, auditable baseline."""

    if target not in {"Price", "Quantity"}:
        return None
    other = "Price" if target == "Quantity" else "Quantity"
    total = positive_number(case.visible.get("Order Total", ""))
    operand = positive_number(case.visible.get(other, ""))
    if total is None or operand is None:
        return None
    value = total / operand
    if target == "Quantity" and value != value.to_integral_value():
        return None
    return float(value)


def baselines(cases: list[Case], target: str) -> dict:
    """Learn median, modal labels and unambiguous item prices on training only."""

    if target == "Item":
        modes = Counter(case.truth for case in cases)
        return {"fallback": min(modes, key=lambda label: (-modes[label], label)), "category": {}, "prices": {}}
    by_category, by_item = defaultdict(list), defaultdict(set)
    for case in cases:
        by_category[case.visible["Category"]].append(case.truth)
        if target == "Price" and case.visible.get("Item"):
            by_item[case.visible["Item"]].add(case.truth)
    return {"fallback": median(case.truth for case in cases),
            "category": {name: median(values) for name, values in by_category.items()},
            "prices": {item: next(iter(values)) for item, values in by_item.items() if len(values) == 1}}


def numeric_prediction(value: float, target: str) -> float:
    return float(round(value) if target == "Quantity" else round(value, 2))


def baseline_predictions(cases: list[Case], target: str, rules: dict) -> dict[str, list]:
    fallback = [rules["category"].get(case.visible.get("Category"), rules["fallback"]) for case in cases]
    return {"exact_arithmetic": [exact_arithmetic(case, target) for case in cases],
            "median_or_mode": fallback if target == "Item" else [numeric_prediction(v, target) for v in fallback],
            "item_price_lookup": [rules["prices"].get(case.visible.get("Item")) for case in cases]}


def learned(method: str, target: str, seed: int):
    """Use fixed CPU estimator settings and a training-fitted categorical vocabulary."""

    choices = {
        "random_forest": (RandomForestRegressor, RandomForestClassifier,
                          {"n_estimators": 48, "max_depth": 8, "min_samples_leaf": 12, "n_jobs": 1}),
        "gradient_boosting": (HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              {"max_iter": 50, "max_leaf_nodes": 15, "early_stopping": False}),
        "linear_or_logistic": (Ridge, LogisticRegression, {}),
    }
    regressor, classifier, params = choices[method]
    cls = classifier if target == "Item" else regressor
    return make_pipeline(DictVectorizer(sparse=False), cls(random_state=seed, **params))


def predict(estimator, cases: list[Case], target: str) -> list[Value | None]:
    if estimator is None:
        return [None] * len(cases)
    predictions = estimator.predict([case.features for case in cases])
    return predictions.tolist() if target == "Item" else [numeric_prediction(float(p), target) for p in predictions]


def measure(cases: list[Case], predictions, target: str) -> dict:
    support = len(cases)
    covered = [(case.truth, value) for case, value in zip(cases, predictions, strict=True) if value is not None]
    if target == "Item":
        results = {"accuracy": (sum(truth == value for truth, value in covered) / len(covered)) if covered else None}
    else:
        errors = [abs(truth - value) for truth, value in covered]
        results = {"mae": float(np.mean(errors)) if covered else None}
    return {**results, "support": support, "predictions": len(covered), "abstentions": support - len(covered),
            "coverage": len(covered) / support if support else 0.}


def item_evidence(cases: list[Case], predictions, modes) -> dict:
    """Require a meaningful paired validation gain before enabling Item suggestions."""

    wins = losses = 0
    for case, value, mode in zip(cases, predictions, modes, strict=True):
        wins += value == case.truth and mode != case.truth
        losses += mode == case.truth and value != case.truth
    gain = (wins - losses) / len(cases)
    p = float(binomtest(wins, wins + losses, alternative="greater").pvalue) if wins + losses else 1.
    return {"gain_over_mode": gain, "p_value": p, "supported": gain >= .01 and p < .05 / 9}


def make_cases(rows, mask, target):
    return [case for row in rows if (case := make_case(row, mask, target)) is not None]


def develop(source: Path, out: Path, seed: int) -> dict:
    columns, rows, source_hash = read_source(source)
    overview = profile(columns, rows, source_hash)
    if (overview["missing"]["Order ID"] or overview["duplicate_rows"] or overview["duplicate_order_ids"]
            or not overview["arithmetic"]["complete"] or overview["arithmetic"]["mismatch"]
            or overview["arithmetic"]["invalid"]):
        raise ValueError(f"Unexpected source profile: {overview}")
    assignments = assigned_orders(rows, seed)
    out.mkdir(parents=True, exist_ok=False)
    assignment = out / "order_splits.csv"
    with assignment.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order_id", "split"))
        writer.writerows(sorted(assignments.items()))
    save(out / "profile.json", overview)
    report = {"dataset": {"file": source.name, "source": "Kaggle / Ahmed Mohamed",
                          "license_as_supplied": "CC BY-SA 4.0", "synthetic": True},
              "profile": overview, "seed": seed, "split_sha256": digest(assignment),
              "row_counts": Counter(assignments[row["Order ID"]] for row in rows),
              "protocol_sha256": digest(Path(__file__)), "registry_sha256": digest(REGISTRY),
              "validation": {}, "frozen_cases": {}}
    train = [row for row in rows if assignments[row["Order ID"]] == "train"]
    validation = [row for row in rows if assignments[row["Order ID"]] == "validation"]
    bundle = {}
    for pattern, mask in MASKS.items():
        for target in TARGETS:
            if target not in mask:
                continue
            name = f"{pattern}/{target}"
            fit_rows = make_cases(train, mask, target)
            val_rows = make_cases(validation, mask, target)
            if not fit_rows or not val_rows:
                raise ValueError(f"Insufficient observed truth and features for {name}")
            rules = baselines(fit_rows, target)
            reference = baseline_predictions(val_rows, target, rules)
            scores = {method: measure(val_rows, values, target) for method, values in reference.items()}
            candidates = {}
            for method in METHODS:
                estimator = learned(method, target, seed)
                estimator.fit([case.features for case in fit_rows], [case.truth for case in fit_rows])
                predicted = predict(estimator, val_rows, target)
                scores[method] = measure(val_rows, predicted, target)
                if target == "Item":
                    scores[method]["evidence"] = item_evidence(val_rows, predicted, reference["median_or_mode"])
                candidates[method] = estimator
            winner = min(METHODS, key=lambda method: scores[method]["mae"]) if target != "Item" else max(
                METHODS, key=lambda method: scores[method]["accuracy"])
            enabled = target != "Item" or scores[winner]["evidence"]["supported"]
            bundle[name] = (target, mask, rules, candidates[winner] if enabled else None)
            report["validation"][name] = scores
            report["frozen_cases"][name] = {"winner": winner, "model_enabled": enabled, "training_support": len(fit_rows),
                                              "estimate_field": f"{target.casefold()}_estimated",
                                              "mode": "review_only"}
    artifact = out / "experimental.joblib"
    joblib.dump(bundle, artifact)
    report["artifact_sha256"] = digest(artifact)
    save(out / "selection.json", report)
    return report


def test_once(source: Path, out: Path) -> dict:
    """Open the fixed test partition once after selection and artifact verification."""

    selection = out / "selection.json"
    report = json.loads(selection.read_text(encoding="utf-8"))
    for path, expected in ((out / "order_splits.csv", report["split_sha256"]),
                           (out / "experimental.joblib", report["artifact_sha256"]),
                           (Path(__file__), report["protocol_sha256"]), (REGISTRY, report["registry_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"Frozen input changed: {path.name}")
    if digest(source) != report["profile"]["source_sha256"]:
        raise ValueError("Raw restaurant data changed")
    bundle = joblib.load(out / "experimental.joblib")
    with (out / "test-scored.lock").open("x", encoding="utf-8") as lock:
        lock.write(digest(selection) + "\n")
    with (out / "order_splits.csv").open(newline="", encoding="utf-8") as stream:
        ids = {row["order_id"] for row in csv.DictReader(stream) if row["split"] == "test"}
    _, rows, source_hash = read_source(source)
    if source_hash != report["profile"]["source_sha256"]:
        raise ValueError("Raw restaurant data changed while scoring")
    heldout = [row for row in rows if row["Order ID"] in ids]
    report["test"] = {}
    for name, (target, mask, rules, estimator) in bundle.items():
        cases = make_cases(heldout, mask, target)
        estimates = baseline_predictions(cases, target, rules)
        estimates["selected_model"] = predict(estimator, cases, target)
        report["test"][name] = {method: measure(cases, values, target) for method, values in estimates.items()}
    save(out / "results.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "develop", "test"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.stage == "profile":
        print(json.dumps(profile(*read_source(args.source)), indent=2))
    else:
        report = (develop(args.source, args.output, args.seed) if args.stage == "develop"
                  else test_once(args.source, args.output))
        print(json.dumps({"row_counts": report["row_counts"], "artifact_sha256": report["artifact_sha256"],
                          "frozen_cases": report["frozen_cases"]}, indent=2))


if __name__ == "__main__":
    main()
