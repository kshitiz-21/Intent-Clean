"""Fit Phase 2 one-vs-rest classifiers using only grouped training examples."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.detect import Detector, LogisticCode, settings_digest
from src.profile import Profiler, Settings
from training.corrupt import RATES
from training.features import Examples, synthetic_examples, uci_examples

DEFAULT_MODEL = Path("models/detector.json")
DEFAULT_SYNTHETIC = Path("data/synthetic")
DEFAULT_UCI = Path("data/development/uci-restaurant-232")
DEFAULT_SEED = 20260408


def _classifier(seed: int) -> LogisticRegression:
    return LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=300, random_state=seed)


def _threshold(truth: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    best = (0.0, 0.0, 1.0)
    for threshold in np.linspace(0.05, 0.95, 91):
        predicted = scores >= threshold
        tp = np.count_nonzero(predicted & truth)
        fp = np.count_nonzero(predicted & ~truth)
        fn = np.count_nonzero(~predicted & truth)
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        if (f1, precision, threshold) > best:
            best = (float(f1), float(precision), float(threshold))
    return best[2], best[0]


def fit(batches: Sequence[Examples], seed: int, settings: Settings) -> Detector:
    """Fit independent binary models and choose thresholds on group-held-out predictions."""

    vectors: dict[str, list[tuple[float, ...]]] = defaultdict(list)
    targets: dict[str, list[bool]] = defaultdict(list)
    groups: dict[str, list[str]] = defaultdict(list)
    datasets: dict[str, int] = defaultdict(int)
    for batch in batches:
        for site, group in zip(batch.candidates, batch.groups, strict=True):
            if site.code not in batch.eligible_codes:
                continue
            event = (site.code, site.key)
            # Positive labels are joined only after profiling. Their coordinates do not enter X.
            vectors[site.code].append(site.features)
            targets[site.code].append(event in batch.positives)
            groups[site.code].append(group)
            datasets[group.split(":", 1)[0]] += 1

    config = settings.rules["learning"]
    rules_only, models, diagnostics = {}, {}, {}
    with threadpool_limits(limits=1):
        for code in sorted(settings.rules["issue_codes"]):
            labels = np.asarray(targets[code], dtype=bool)
            group_ids = np.asarray(groups[code], dtype=str)
            pos = int(labels.sum())
            neg = len(labels) - pos
            positive_groups = len(set(group_ids[labels]))
            diagnostics[code] = {"positive_examples": pos, "negative_examples": neg, "positive_groups": positive_groups}
            if pos < config["min_positive"] or neg < config["min_negative"] or positive_groups < config["min_positive_groups"]:
                rules_only[code] = f"Insufficient labelled examples or groups ({pos} positive, {neg} negative, {positive_groups} positive groups)"
                continue
            X = np.asarray(vectors[code], dtype=np.float64)
            splits = GroupKFold(n_splits=config["folds"], shuffle=True, random_state=seed)
            out_of_fold = np.full(len(X), np.nan)
            for train, held in splits.split(X, labels, groups=group_ids):
                if len(set(labels[train])) < 2:
                    break
                model = _classifier(seed).fit(X[train], labels[train])
                out_of_fold[held] = model.predict_proba(X[held])[:, 1]
            if not np.isfinite(out_of_fold).all():
                rules_only[code] = "A grouped training fold lacked both classes"
                continue
            threshold, f1 = _threshold(labels, out_of_fold)
            final = _classifier(seed).fit(X, labels)
            models[code] = LogisticCode(float(final.intercept_[0]), final.coef_[0].tolist(), threshold)
            diagnostics[code]["grouped_cv_f1"] = f1
    return Detector(seed, settings_digest(settings), models, rules_only,
                    {"feature_rows_by_dataset": dict(datasets), "codes": diagnostics})


def main() -> None:
    """Fit on the explicitly allowed development training partitions."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, default=DEFAULT_SYNTHETIC)
    parser.add_argument("--uci", type=Path, default=DEFAULT_UCI)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    settings = Settings.load()
    profiler = Profiler(settings)
    try:
        batches = []
        for rate in RATES:
            batches.append(synthetic_examples(args.synthetic, "train", rate, profiler))
            batches.append(uci_examples(args.uci, "train", rate, args.seed, profiler))
        detector = fit(batches, args.seed, settings)
        detector.save(args.model)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(detector.models)} learned issue codes and {len(detector.rules_only)} rules-only codes to {args.model}")


if __name__ == "__main__":
    main()
