"""Recheck the existing frozen W3 on the synthetic development protocol."""

import argparse
import json
from pathlib import Path

from src.profile import Settings
from src.workers import load_worker
from training.freeze import _metrics, _scores
from training.restaurant_missing import digest, save
from training.worker_data import WorkerControls, worker_examples

import yaml


def reference() -> dict:
    """Score the unchanged delivery-duration worker on its validation partition."""

    root = Path("data/synthetic-scale-pos")
    uci = Path("data/development/uci-restaurant-232")
    config = yaml.safe_load(Path("config/training_pos_400k.yaml").read_text(encoding="utf-8"))
    registry = Path("config/model_registry.yaml")
    entry = yaml.safe_load(registry.read_text(encoding="utf-8"))["workers"]["W3"]
    worker = load_worker("W3")
    controls = WorkerControls(**config["worker_controls"])
    all_cases, hashes = worker_examples(root, uci, "validation", config["seed"], Settings.load(), controls)
    validation = all_cases["W3"]
    # The original normalized error used the IQR of Phase 3 fitting cases. Recover that scale
    # from the saved validation metrics rather than opening training or any held-out split.
    benchmark = Path("experiments/phase3-release-benchmark.json")
    released = json.loads(benchmark.read_text(encoding="utf-8"))
    w3 = released["workers"]["W3"]
    prior = w3["candidates"][w3["provisional_best_index"]]
    if (prior["artifact_sha256"] != entry["artifact_sha256"] or prior["threshold"] != worker.threshold
            or any(released["validation_sources"].get(name) != checksum for name, checksum in hashes.items())):
        raise ValueError("Runtime W3 or synthetic validation differs from its released benchmark")
    scale = prior["metrics"]["mae_minutes"] / prior["metrics"]["normalized_mae"]
    metrics = _metrics(validation, _scores(worker.model, validation, "regression", 0.0), "W3", worker.threshold, scale)
    return {"target": "delivery_minutes", "status": worker.status, "threshold": worker.threshold,
            "artifact_sha256": entry["artifact_sha256"], "registry_sha256": digest(registry),
            "source_benchmark_sha256": digest(benchmark), "metrics": metrics,
            "experimental_scope": "Price, Quantity and Item only; cannot substitute for delivery duration",
            "validation_partition": "synthetic-scale-pos / 10pct / validation"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = reference()
    save(args.output, result)
    print(json.dumps(result, indent=2))
