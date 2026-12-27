"""Promote measured development candidates into the local worker registry."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import yaml

from src.detect import settings_digest, write_document
from src.profile import Settings
from src.workers import WORKERS, feature_hash, load_worker
from src.workers.base import FrozenModel, preprocessing_digest


def release(run: Path, root: Path) -> dict:
    """Record selection and publish each eligible content-addressed artifact."""

    benchmark = json.loads((run / "experiments" / "phase3-workers.json").read_text(encoding="utf-8"))
    tuned = json.loads((run / "w7-validation.json").read_text(encoding="utf-8"))
    settings = Settings.load(root / "config")
    config_hash = settings_digest(settings)
    if benchmark["configuration_sha256"] != config_hash or benchmark["fitting_feature_rows_total"] != tuned["fitting_feature_rows"]:
        raise ValueError("Qualification artifacts do not match the current configuration")
    if set(benchmark["workers"]) != set(WORKERS):
        raise ValueError("All eight workers must have benchmark evidence")
    registry = {"release": "", "status": "development_validated", "configuration_sha256": config_hash,
                "benchmark": "experiments/phase3-release-benchmark.json",
                "anomaly_validation": "experiments/phase3-release-w7-validation.json", "workers": {}}
    for name, worker in benchmark["workers"].items():
        if worker["feature_sha256"] != feature_hash(name):
            raise ValueError(f"Worker {name} changed after qualification")
        if any(candidate["status"] != "measured" for candidate in worker["candidates"]):
            raise ValueError(f"Missing measured candidate for {name}")
        chosen = worker["candidates"][worker["provisional_best_index"]]
        validation = {
            "primary_metric": chosen["primary_metric"], "best_learned": chosen["primary_value"],
            "rules_baseline": worker["baseline"]["primary_value"], "support": chosen["metrics"]["support"],
            "positive_support": chosen["metrics"]["positive_support"],
            "precision": chosen["metrics"]["repair_precision"], "recall": chosen["metrics"]["repair_recall"],
        }
        entry = {"feature_sha256": worker["feature_sha256"], "training_data_sha256": worker["training_data_sha256"],
                 "validation": validation, "artifact_sha256": None, "preprocessing_sha256": None}
        if name == "W7":
            anomaly = tuned["workers"]["W7"]["baseline"]["tuned_validation"]
            entry.update(status="review_only", algorithm="rules", threshold=0.5,
                         reason="Item-ledger-gated rules tied learned candidates on synthetic validation; "
                                "without a complete independently confirmed ledger no policy met both operating targets.")
            validation.update(ledger_flag_f1=anomaly["flag_f1"], ledger_genuine_flags=anomaly["genuine_flags"])
        elif name in {"W1", "W2", "W4", "W8"} and worker["baseline"]["primary_value"] >= chosen["primary_value"]:
            entry.update(status="rules_only", algorithm="rules", threshold=worker["baseline"]["threshold"],
                         reason="The guarded rules baseline matched or exceeded the measured learned candidate.")
        else:
            candidate_dir = (run / "experiments" / "slm-candidates").resolve()
            path = run / chosen["candidate_artifact"]
            if path.is_symlink() or path.resolve().parent != candidate_dir:
                raise ValueError("Worker candidate is outside the trusted experiment directory")
            raw = path.read_bytes()
            fingerprint = sha256(raw).hexdigest()
            if fingerprint != chosen["artifact_sha256"]:
                raise ValueError(f"Artifact hash mismatch for {name}")
            model = joblib.load(BytesIO(raw))
            if (not isinstance(model, FrozenModel) or model.kind != WORKERS[name].kind
                    or preprocessing_digest(model) != chosen["preprocessing_sha256"]):
                raise ValueError(f"Preprocessing hash mismatch for {name}")
            artifact = Path("models/slm") / f"{name.lower()}-{fingerprint[:16]}.joblib"
            (root / artifact).parent.mkdir(parents=True, exist_ok=True)
            with (root / artifact).open("wb" if not (root / artifact).exists() else "rb") as stream:
                if stream.mode == "wb":
                    stream.write(raw)
                elif stream.read() != raw:
                    raise ValueError("Release artifact path already contains different data")
            review = name == "W3" or (name in {"W5", "W6"} and not worker["selection"]["precision_gate_passed"])
            reason = ("Estimate proposals need review: modest gain over the median and limited accuracy within ten minutes."
                      if name == "W3" else "Did not clear the 0.95 development precision gate."
                      if review else "Cleared the 0.95 development precision gate with identity guards.")
            entry.update(status="review_only" if review else "frozen", algorithm=chosen["family"],
                         variant=chosen["variant"], threshold=chosen["threshold"], artifact=artifact.as_posix(),
                         artifact_sha256=fingerprint, preprocessing_sha256=chosen["preprocessing_sha256"],
                         reason=reason)
        registry["workers"][name] = entry
    release_identity = json.dumps([config_hash, registry["workers"]], sort_keys=True)
    registry["release"] = f"slm-dev-{benchmark['seed']}-{sha256(release_identity.encode()).hexdigest()[:10]}"
    write_document(root / registry["benchmark"], benchmark)
    write_document(root / registry["anomaly_validation"], tuned)
    config = root / "config"
    with NamedTemporaryFile("w", dir=config, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yaml.safe_dump(registry, stream, sort_keys=False)
            stream.close()
            temporary.replace(config / "model_registry.yaml")
        finally:
            temporary.unlink(missing_ok=True)
    for worker in WORKERS:
        load_worker(worker, root)
    return registry


def main() -> None:
    """Publish a worker release from qualified local development artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("data/phase3/qualification"))
    args = parser.parse_args()
    result = release(args.run_root, Path("."))
    for worker, entry in result["workers"].items():
        print(worker, entry["status"], entry["algorithm"])


if __name__ == "__main__":
    main()
