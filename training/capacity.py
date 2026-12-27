"""Count the scaled development matrices and time a disposable candidate pilot."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from src.detect import write_document
from src.profile import Settings
from src.workers import WORKERS
from training.freeze import SPECIFICATIONS, _design, _run, prepare_development
from training.worker_data import Example


def _pilot_sample(examples: list[Example], limit: int, seed: int) -> list[Example]:
    if len(examples) <= limit:
        return examples
    rng = Random(seed)
    positive = [item for item in examples if item.repair]
    negative = [item for item in examples if not item.repair]
    selected = min(len(positive), max(1, round(limit * len(positive) / len(examples)))) if positive else 0
    controls = min(len(negative), limit - selected)
    return rng.sample(positive, selected) + rng.sample(negative, controls)


def assess(config: dict, uci: Path, pilot_cases: int) -> dict[str, object]:
    """Prepare the exact configured cases and estimate a full benchmark from measured pilots."""

    seed = config["seed"]
    start = perf_counter()
    development = prepare_development(Path(config["synthetic"]["output"]), uci, seed, Settings.load(), config)
    preparation_time = perf_counter() - start
    workers = {}
    for worker, sets in development.cases.items():
        kind = WORKERS[worker].kind
        fitting, calibration, validation = sets
        max_anomaly = development.controls.anomaly_fit_max_rows
        counts = {}
        for part, values in zip(("fit", "calibration", "validation"), sets, strict=True):
            matrix, _ = _design(values, kind, seed=seed, anomaly_max_rows=max_anomaly)
            counts[part] = {"cases": len(values), "scored_choice_rows": sum(len(item.case.choices) for item in values),
                            "design_rows": len(matrix), "groups": len({item.group for item in values})}
        worker_runs = []
        if pilot_cases:
            sampled = [_pilot_sample(part, pilot_cases, seed) for part in sets]
            samples = [len(_design(part, kind, seed=seed, anomaly_max_rows=max_anomaly)[0]) for part in sampled]
            ratios = [
                counts["fit"]["design_rows"] / max(1, samples[0]),
                len(calibration) / max(1, len(sampled[1])),
                len(validation) / max(1, len(sampled[2])),
            ]
            known = [float(item.truth) for item in sampled[0] if worker == "W3" and item.repair and item.truth is not None]
            median = float(np.median(known)) if known else 0.0
            scale = max(1.0, float(np.quantile(known, 0.75) - np.quantile(known, 0.25))) if known else 1.0
            for spec in SPECIFICATIONS[worker]:
                print(f"Pilot {worker} {spec.family} {spec.variant}".rstrip(), flush=True)
                run, _ = _run(spec, worker, *sampled, scale, median, seed, max_anomaly)
                if run["status"] == "measured":
                    lo = run["fit_and_threshold_seconds"] * max(ratios[:2]) + run["validation_seconds"] * 5 * ratios[2]
                    if spec.family in {"knn_regression", "local_outlier_factor", "one_class_svm"}:
                        extra = max(1.0, ratios[0])
                    elif spec.family in {"random_forest", "random_forest_regression", "gradient_boosting"}:
                        extra = max(1.0, np.log1p(counts["fit"]["design_rows"]) / np.log1p(max(1, samples[0])))
                    else:
                        extra = 1.3
                    hi = lo * max(1.5, float(extra)) * 1.3
                    run["estimated_full_seconds"] = [lo, hi]
                worker_runs.append({name: value for name, value in run.items() if name in {
                    "family", "variant", "status", "reason", "estimated_full_seconds", "fit_and_threshold_seconds",
                    "validation_seconds", "peak_traced_bytes",
                }})
            counts["pilot_cases"] = [len(part) for part in sampled]
            counts["pilot_design_rows"] = samples
            counts["pilot"] = worker_runs
        workers[worker] = counts
    estimates = [run["estimated_full_seconds"] for worker in workers.values()
                 for run in worker.get("pilot", []) if "estimated_full_seconds" in run]
    fitting_rows = sum(worker["fit"]["design_rows"] for worker in workers.values())
    target = config["minimum_fit_design_rows"]
    return {"preparation_seconds": preparation_time, "sources": development.source_counts, "workers": workers,
            "fit_design_rows_across_workers": fitting_rows, "fit_design_target": target,
            "fit_design_shortfall": max(0, target - fitting_rows),
            "estimated_total_seconds": [preparation_time + sum(pair[index] for pair in estimates) for index in (0, 1)]
            if estimates else None, "pilot_candidates_measured": len(estimates),
            "estimate_scope": "CPU validation sweep with one setting per family and three W2 activations. "
                              "Excludes download, annotation, final testing and additional tuning."}


def main() -> None:
    """Write the local capacity report without publishing model artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/training_400k.yaml"))
    parser.add_argument("--uci", type=Path, default=Path("data/development/uci-restaurant-232"))
    parser.add_argument("--pilot-cases", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("experiments/training-400k-capacity.json"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        report = assess(config, args.uci, args.pilot_cases)
    write_document(args.output, report)
    print(json.dumps({key: report[key] for key in ("preparation_seconds", "fit_design_rows_across_workers",
                                                    "estimated_total_seconds", "pilot_candidates_measured")}))


if __name__ == "__main__":
    main()
