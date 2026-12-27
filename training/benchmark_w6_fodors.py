"""Select a W6 model offline, then score the locked Fodors–Zagat holdout once."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import chain
import json
from math import sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import yaml

from src.profile import Settings
from src.workers import feature_hash, load_worker
from src.workers.base import FrozenModel, Record, SourcePolicy, preprocessing_digest
from src.workers.w6_outlet import OutletWorker
from training import fodors_zagat as fz

MIN_PRECISION = .95
REGISTRY = Path("config/model_registry.yaml")
SYNTHETIC = Path("data/synthetic-scale-pos")
DEFAULT_SPLIT = Path("data/external/fodors_zagat/split")
DEFAULT_RUN = Path("data/external/fodors_zagat/w6")
REPORT = Path("experiments/w6-fodors-zagat.json")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_partition(root: Path, split: Path, part: str, manifest: dict) -> tuple[dict, list]:
    """Verify one partition's provenance without opening another partition file."""

    files = ("assignment.csv", "seed.json", f"{part}.csv")
    if any(fz.digest(split / name) != manifest["split_sha256"][name] for name in files):
        raise ValueError("Saved Fodors–Zagat split changed")
    if fz.digest(root / "records.zip") != manifest["raw_sha256"]["records.zip"]:
        raise ValueError("Fodors–Zagat raw listings changed")
    records = fz.read_records(root)
    with (split / "assignment.csv").open(newline="", encoding="utf-8") as stream:
        keys = {(int(row["side"]), row["record_id"]) for row in csv.DictReader(stream) if row["split"] == part}
    pairs = fz.read_pairs(split / f"{part}.csv")
    if any(pair.left not in keys or pair.right not in keys for pair in pairs):
        raise ValueError("Saved pair crosses the assigned partition")
    return {key: records[key] for key in keys}, pairs


def _matrix(records, pairs):
    return [fz.features(records[pair.left], records[pair.right]) for pair in pairs], [pair.match for pair in pairs]


def _synthetic(part: str) -> tuple[list, list, list, dict]:
    """Read only the requested synthetic development partition and retain guards outside X."""

    if part not in {"train", "validation"}:
        raise ValueError("Only synthetic development partitions are allowed")
    base = SYNTHETIC / "scenarios" / "10pct" / part
    labels = _load(base / "gold.json")["outlet_matches"]
    needed = {key for label in labels for key in label["row_ids"]}
    records = {}
    hashes = {"gold.json": fz.digest(base / "gold.json")}
    sources = sorted(path for path in (base / "data").glob("*/*.csv") if path.name in {"outlets.csv", "listings.csv"})
    for path in sources:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["row_id"] in needed:
                    records[row["row_id"]] = Record(row["row_id"], path.stem, path.parent.name, row)
        hashes[path.relative_to(base).as_posix()] = fz.digest(path)
    worker = OutletWorker(Settings.load())
    policy = SourcePolicy(outlet_namespace="synthetic-registry")
    matrix, truth, safe = [], [], []
    for label in labels:
        left, right = (records[key] for key in label["row_ids"])
        case = worker.case(right, "outlet_name", policy, peers=((left, policy),))
        choice, = case.choices
        # Preserve text slots and mask every registry/ID slot, including for the baseline.
        matrix.append((0., 0., 0., 0., choice.features[4], choice.features[5], 0., choice.features[7]))
        truth.append(label["same_outlet"])
        safe.append(choice.safe)
    return matrix, truth, safe, hashes


def fit(sources: list[tuple[list, list]], seed: int) -> FrozenModel:
    """Use one fixed logistic model and balance source and label contributions."""

    weights = []
    for _, labels in sources:
        classes = Counter(labels)
        if len(classes) != 2:
            raise ValueError("Training sources need both classes")
        weights.extend(len(labels) / classes[label] / (2 * len(labels)) for label in labels)
    weights = np.asarray(weights)
    weights *= len(weights) / weights.sum()
    matrix, truth = (list(chain.from_iterable(source[index] for source in sources)) for index in (0, 1))
    model = Pipeline([
        ("text_only", ColumnTransformer([("raw_text", "passthrough", [4, 5, 7])])),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(random_state=seed, max_iter=1000, solver="lbfgs")),
    ])
    model.fit(matrix, truth, scale__sample_weight=weights, model__sample_weight=weights)
    return FrozenModel("rank", model)


def metrics(predictions, truth) -> dict:
    """Calculate pair metrics and a 95% Wilson precision interval."""

    predicted, actual = np.asarray(predictions, dtype=bool), np.asarray(truth, dtype=bool)
    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    n = tp + fp
    precision = tp / n if n else None
    interval = None
    if n:
        z = 1.959963984540054
        factor = 1 + z * z / n
        center = (precision + z * z / (2 * n)) / factor
        radius = z * sqrt((precision * (1 - precision) + z * z / (4 * n)) / n) / factor
        interval = [max(0., center - radius), min(1., center + radius)]
    return {"pairs": len(actual), "positives": int(actual.sum()), "negatives": len(actual) - int(actual.sum()),
            "predicted_matches": n, "true_matches": tp, "false_merges": fp, "missed_matches": fn,
            "precision": precision, "precision_wilson_95": interval,
            "recall": tp / (tp + fn) if tp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}


def _at(scores, labels, threshold, guard=True):
    return metrics((scores >= threshold) & guard, labels)


def _options(current, supplied, blocked, synthetic, synthetic_safe):
    """Apply the same threshold to both Fodors views and the synthetic safety check."""

    def result(threshold):
        a = _at(*supplied, threshold)
        b = _at(*blocked, threshold)
        s = _at(*synthetic, threshold, np.asarray(synthetic_safe))
        safe = (s["precision"] or 0.) >= MIN_PRECISION and s["false_merges"] == 0
        qualified = safe and min(a["precision"] or 0., b["precision"] or 0.) >= MIN_PRECISION
        return {"threshold": float(threshold), "supplied": a, "blocked": b, "synthetic_guarded": s,
                "synthetic_qualified": safe, "precision_gate": qualified}

    def rank(entry):
        a, b = entry["supplied"], entry["blocked"]
        f1 = ((a["f1"] or 0.) + (b["f1"] or 0.)) / 2
        precision = min(a["precision"] or 0., b["precision"] or 0.)
        meaningful = min(a["predicted_matches"], b["predicted_matches"]) >= 5
        return (entry["precision_gate"], entry["synthetic_qualified"],
                f1 if entry["precision_gate"] else float(meaningful),
                f1 if entry["precision_gate"] else precision, f1, entry["threshold"])

    thresholds = [current] if current is not None else sorted(set(chain(supplied[0], blocked[0], synthetic[0], (.5,))))
    return max((result(threshold) for threshold in thresholds), key=rank)


def develop(root: Path, split: Path, run: Path) -> dict:
    """Use only Fodors training/validation and synthetic development to freeze a choice."""

    manifest = _load(split / "manifest.json")
    seed = _load(split / "seed.json")["seed"]
    train_records, train_pairs = read_partition(root, split, "train", manifest)
    val_records, val_pairs = read_partition(root, split, "validation", manifest)
    blocked_pairs = fz.blocked(val_records, val_pairs)
    fz_train = _matrix(train_records, train_pairs)
    fz_val, fz_blocked = _matrix(val_records, val_pairs), _matrix(val_records, blocked_pairs)
    syn_train, syn_y, _, syn_train_hashes = _synthetic("train")
    syn_val, syn_val_y, guards, syn_val_hashes = _synthetic("validation")
    current = load_worker("W6")
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    original = registry["workers"]["W6"]
    models = {"current": current.model, "fodors_train": fit([fz_train], seed),
              "synthetic_and_fodors_train": fit([(syn_train, syn_y), fz_train], seed)}
    options = {}
    for name, model in models.items():
        options[name] = _options(current.threshold if name == "current" else None,
                                 (model.scores(fz_val[0]), fz_val[1]),
                                 (model.scores(fz_blocked[0]), fz_blocked[1]),
                                 (model.scores(syn_val), syn_val_y), guards)
    eligible = [name for name, value in options.items() if value["synthetic_qualified"]]
    if eligible:
        def order(name):
            choice = options[name]
            a, b = choice["supplied"], choice["blocked"]
            f1 = ((a["f1"] or 0.) + (b["f1"] or 0.)) / 2
            support = min(a["predicted_matches"], b["predicted_matches"]) >= 5
            precision = min(a["precision"] or 0., b["precision"] or 0.)
            return (choice["precision_gate"], f1 if choice["precision_gate"] else float(support),
                    f1 if choice["precision_gate"] else precision, f1, name == "current")
        selected = max(eligible, key=order)
    else:
        selected = "current"
    performed = options[selected]
    # The benchmark has no shared trusted outlet registry. Its predictions are review suggestions.
    status = "frozen" if performed["precision_gate"] else "review_only"
    run.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for name, model in models.items():
        file = run / f"{name}.joblib"
        if name == "current":
            file.write_bytes(Path(original["artifact"]).read_bytes())
        else:
            joblib.dump(model, file)
        artifacts[name] = {"artifact_sha256": fz.digest(file), "preprocessing_sha256": preprocessing_digest(model)}
    report = {"seed": seed, "selected": selected, "release_status": status, "threshold": performed["threshold"],
              "split": manifest, "split_manifest_sha256": fz.digest(split / "manifest.json"),
              "original_registry_entry": original, "validation": options, "artifacts": artifacts,
              "training_pairs": {"fodors": len(train_pairs), "synthetic": len(syn_train)},
              "validation_blocking": {"labelled_positives_retained": sum(pair.match for pair in blocked_pairs),
                                      "labelled_positives_available": sum(pair.match for pair in val_pairs)},
              "synthetic_training_sha256": _hash(syn_train_hashes),
              "synthetic_validation_sha256": _hash(syn_val_hashes),
              "adapter_sha256": fz.digest(Path(fz.__file__)),
              "protocol_sha256": fz.digest(Path(__file__)), "w6_feature_sha256": feature_hash("W6")}
    fz._json(run / "selection.json", report)
    return report


def test_once(root: Path, split: Path, run: Path) -> dict:
    """Score both frozen contenders on the test views without selection or tuning."""

    report = _load(run / "selection.json")
    if (report["split_manifest_sha256"] != fz.digest(split / "manifest.json") or
        report["adapter_sha256"] != fz.digest(Path(fz.__file__)) or
        report["protocol_sha256"] != fz.digest(Path(__file__)) or
        report["w6_feature_sha256"] != feature_hash("W6")):
        raise ValueError("Frozen split, adapter, or protocol changed")
    models = {}
    for name in dict.fromkeys(("current", report["selected"])):
        path = run / f"{name}.joblib"
        if fz.digest(path) != report["artifacts"][name]["artifact_sha256"]:
            raise ValueError("Frozen model artifact changed")
        models[name] = joblib.load(path)
    # Claim the run before opening test labels. Any failure requires inspecting the receipt.
    with (run / "test-scored.lock").open("x", encoding="utf-8") as lock:
        lock.write(fz.digest(run / "selection.json") + "\n")
    rows, pairs = read_partition(root, split, "test", report["split"])
    blocked = fz.blocked(rows, pairs)
    test_views = {"supplied": _matrix(rows, pairs), "blocked": _matrix(rows, blocked)}
    report["test"] = {
        name: {view: _at(model.scores(matrix), labels, report["validation"][name]["threshold"])
               for view, (matrix, labels) in test_views.items()}
        for name, model in models.items()
    }
    report["test_blocking"] = {"labelled_positives_retained": sum(pair.match for pair in blocked),
                               "labelled_positives_available": sum(pair.match for pair in pairs)}
    report["runtime_on_fodors"] = {view: metrics([False] * len(labels), labels) for view, (_, labels) in test_views.items()}
    if any(fz.digest(root / name) != expected for name, expected in report["split"]["raw_sha256"].items()):
        raise ValueError("Supplied files changed")
    fz._json(run / "results.json", report)
    return report


def publish(run: Path) -> None:
    """Record the pre-test selection in the registry and aggregate evidence in Git."""

    report = _load(run / "results.json")
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    entry = dict(report["original_registry_entry"])
    if registry["workers"]["W6"] != entry:
        raise ValueError("W6 registry changed after development started")
    name = report["selected"]
    artifact = report["artifacts"][name]
    payload = (run / f"{name}.joblib").read_bytes()
    if sha256(payload).hexdigest() != artifact["artifact_sha256"]:
        raise ValueError("Frozen artifact hash changed")
    if name != "current":
        path = Path("models/slm") / f"w6-{artifact['artifact_sha256'][:16]}.joblib"
        if path.exists() and fz.digest(path) != artifact["artifact_sha256"]:
            raise ValueError("Existing model artifact differs")
        if not path.exists():
            path.write_bytes(payload)
        hashes = [report["split"]["raw_sha256"]["records.zip"], report["split"]["split_sha256"]["train.csv"]]
        if name == "synthetic_and_fodors_train":
            hashes.append(report["synthetic_training_sha256"])
        entry.update(artifact=path.as_posix(), **artifact, training_data_sha256=_hash(hashes))
    entry.update(status=report["release_status"], threshold=report["threshold"],
                 reason=("Outlet-disjoint validation met both precision gates and the synthetic safety check."
                         if report["release_status"] == "frozen" else
                         "Outlet-disjoint validation did not qualify for auto-apply; W6 is review-only."))
    entry["fodors_zagat"] = {"benchmark": REPORT.as_posix(), "selection": name,
                             "adapter_sha256": report["adapter_sha256"], "protocol_sha256": report["protocol_sha256"],
                             "split_manifest_sha256": report["split_manifest_sha256"],
                             "selection_sha256": fz.digest(run / "selection.json"),
                             "validation": report["validation"][name], "scope": "US restaurant listing review"}
    entry["version"] = "w6-fz-" + _hash(entry)[:12]
    registry["workers"]["W6"] = entry
    fz._json(REPORT, report)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=REGISTRY.parent, delete=False) as stream:
        yaml.safe_dump(registry, stream, sort_keys=False)
    Path(stream.name).replace(REGISTRY)
    load_worker("W6")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "test", "publish"))
    parser.add_argument("--source", type=Path, default=Path("GS Dataset"))
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if args.stage == "publish":
        publish(args.run)
    else:
        task = develop if args.stage == "develop" else test_once
        output = task(args.source, args.split, args.run)
        print(json.dumps({k: output[k] for k in ("selected", "threshold", "release_status", "validation")
                          + (("test", "test_blocking") if args.stage == "test" else ())}, indent=2))


if __name__ == "__main__":
    main()
