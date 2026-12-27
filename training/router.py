"""Fit and compare the Phase 4 router on hand-authored development cases."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.contracts import Issue
from src.detect import settings_digest, write_document
from src.profile import Settings
from src.router import CONTEXT, WORKER_IDS, Router, RouterModel, issue_features
from training.router_examples import EXACT, EXAMPLES


def _examples(split: int) -> tuple[list[Issue], dict[str, str], dict[str, list[str]]]:
    issues, labels, scope = [], {}, {}
    for target, (table, column, *splits) in EXAMPLES.items():
        for number, text in enumerate(splits[split]):
            identifier = f"authored-{split}-{target}-{number}"
            issues.append(Issue(id=identifier, snapshot="router-development", code="UNCLASSIFIED",
                                table=table, column=column, row_ids=[], score=0.65,
                                evidence={"description": text}))
            labels[identifier] = target
            scope[identifier] = sorted(WORKER_IDS)
    return issues, labels, scope


def _metrics(router: Router, issues: list[Issue], labels: dict, scope: dict) -> dict[str, float | int | None]:
    _, routes = router.route(issues, "router-development", admissible=scope)
    reviews = sum(item.destination == "REVIEW" for item in routes)
    correct = sum(item.destination == labels[item.issue_id] for item in routes)
    correct_reviews = sum(item.destination == labels[item.issue_id] == "REVIEW" for item in routes)
    wrong_dispatch = len(routes) - reviews - (correct - correct_reviews)
    supported = sum(expected != "REVIEW" for expected in labels.values())
    return {
        "cases": len(routes), "accuracy": correct / len(routes), "reviews": reviews,
        "review_rate": reviews / len(routes), "wrong_dispatches": wrong_dispatch,
        "dispatch_precision": (correct - correct_reviews) / (len(routes) - reviews) if reviews < len(routes) else None,
        "dispatch_recall": (correct - correct_reviews) / supported if supported else None,
    }


def train(seed: int = 20260419) -> tuple[RouterModel, dict]:
    """Train on fit cases and choose the abstention cut-off on different wording."""

    settings = Settings.load()
    fitting, labels, _ = _examples(0)
    pairs = [issue_features(issue) for issue in fitting]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    text = vectorizer.fit_transform([item[0] for item in pairs])
    matrix = hstack((text, csr_matrix([item[1] for item in pairs])), format="csr")
    with threadpool_limits(limits=1):
        classifier = LogisticRegression(max_iter=500, random_state=seed).fit(matrix, [labels[i.id] for i in fitting])
    model = RouterModel(tuple(classifier.classes_.tolist()), vectorizer.vocabulary_, vectorizer.idf_.tolist(),
                        classifier.coef_.tolist(), classifier.intercept_.tolist(), 1.0, settings_digest(settings))
    calibration, cal_labels, cal_scope = _examples(1)
    probabilities = model.probabilities(calibration)
    cutoffs = sorted({1.0, *(float(score) for score in probabilities.max(axis=1))})
    choices = []
    for value in cutoffs:
        tuned = replace(model, threshold=value)
        scores = _metrics(Router(settings, tuned), calibration, cal_labels, cal_scope)
        precision, recall = scores["dispatch_precision"] or 0, scores["dispatch_recall"] or 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        choices.append(((f1, precision, value), tuned, scores))
    _, model, cal_metrics = max(choices, key=lambda item: item[0])
    validation, val_labels, val_scope = _examples(2)
    exact_issues = [Issue(id=f"exact-{code}", snapshot="router-development", code=code, table="orders",
                         row_ids=[], column="", evidence={}, score=0.9) for code, _ in EXACT]
    exact_labels = {f"exact-{code}": label for code, label in EXACT}
    variants = {"rules_only": Router(settings), "constrained_learned": Router(settings, model)}
    report = {"seed": seed, "source": "hand-authored development descriptions", "fit_cases": len(fitting),
              "calibration_cases": len(calibration), "threshold": model.threshold, "calibration": cal_metrics,
              "validation": {
                  mode: {"ambiguous": _metrics(router, validation, val_labels, val_scope),
                         "exact": _metrics(router, exact_issues, exact_labels, {})}
                  for mode, router in variants.items()
              }}
    return model, report


def main() -> None:
    """Write development routing metrics and an optional JSON router artifact."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/phase4/router-model.json"))
    parser.add_argument("--report", type=Path, default=Path("experiments/phase4-router.json"))
    args = parser.parse_args()
    if args.model.resolve() == args.report.resolve() or Path("config/model_registry.yaml").resolve() in {
        args.model.resolve(), args.report.resolve()
    }:
        parser.error("Router outputs must be separate from the worker registry and each other")
    model, report = train()
    # TfidfVectorizer supplies NumPy integer indices in some supported versions.
    payload = {**asdict(model), "vocabulary": {term: int(index) for term, index in model.vocabulary.items()}}
    write_document(args.model, {"version": 1, "context": CONTEXT, **payload})
    write_document(args.report, report)
    print(f"Router development metrics written to {args.report}")


if __name__ == "__main__":
    main()
