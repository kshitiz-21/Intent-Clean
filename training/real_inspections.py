"""Prepare a local Chicago restaurant-inspection snapshot for development only."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from itertools import pairwise
from pathlib import Path
from random import Random

from src.workers.base import Record, SourcePolicy
from training.generate import write_csv, write_json

REQUIRED = ("inspection_id", "dba_name", "aka_name", "license_", "facility_type", "address",
            "city", "state", "zip", "inspection_date", "inspection_type", "results")
DATASET = "chicago-4ijn-s7e5"
OUTLET_POLICY = SourcePolicy(outlet_namespace=DATASET)


def normalized(value: str) -> str:
    """Normalize spacing and case for blocking without changing source values."""

    return " ".join(value.casefold().split())


def read_export(path: Path) -> list[dict[str, str]]:
    """Read the projected City CSV as text."""

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not set(REQUIRED).issubset(reader.fieldnames or ()):
            raise ValueError(f"Unexpected Chicago inspection headers in {path}")
        return list(reader)


def prepare(source: Path, output: Path, *, seed: int, fit: float, calibration: float,
            validation: float, minimum_fit_rows: int, expected_sha256: str | None = None) -> dict[str, object]:
    """Split businesses before supervised construction, preserving source rows."""

    if not (0 < min(fit, calibration, validation) and abs(fit + calibration + validation - 1) < 1e-9):
        raise ValueError("Partition fractions must be positive and sum to 1")
    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Chicago source CSV does not match the configured snapshot hash")
    raw = read_export(source)
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    keyed = []
    seen = set()
    for row in raw:
        identifier = row["inspection_id"]
        if not identifier or identifier in seen or row["facility_type"] != "Restaurant":
            raise ValueError("Expected unique, nonblank restaurant inspection IDs")
        seen.add(identifier)
        license_id = row["license_"].strip()
        address = normalized(row["address"])
        name = normalized(row["dba_name"])
        city = normalized(row["city"])
        license_key = f"license:{license_id}" if license_id.isdecimal() and int(license_id) > 0 else ""
        address_key = f"place:{name}|{address}|{city}" if name and address else ""
        if license_key and address_key:
            parents[root(address_key)] = root(license_key)
        key = license_key or address_key or f"inspection:{identifier}"
        keyed.append((key, row))
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for key, row in keyed:
        group = sha256(root(key).encode()).hexdigest()[:24]
        groups[group].append({"restaurant_group": group, **row})
    order = sorted(groups)
    Random(seed).shuffle(order)
    limits = (max(minimum_fit_rows, round(fit * len(raw))), round(calibration * len(raw)))
    splits: dict[str, list[dict[str, str]]] = {"fit": [], "calibration": [], "validation": []}
    for group in order:
        split = ("fit" if len(splits["fit"]) < limits[0] else
                 "calibration" if len(splits["calibration"]) < limits[1] else "validation")
        splits[split].extend(groups[group])
    if len(splits["fit"]) < minimum_fit_rows or any(not rows for rows in splits.values()):
        raise ValueError("Not enough grouped inspection records for the requested development split")
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for partition, rows in splits.items():
        write_csv(output / f"{partition}.csv", rows, tuple(rows[0]))
        counts[partition] = {"rows": len(rows), "groups": len({row["restaurant_group"] for row in rows})}
    summary = {"dataset": DATASET, "source_sha256": digest, "input_rows": len(raw), "seed": seed,
               "partitions": counts, "scope": "restaurant inspection records", "fit_minimum": minimum_fit_rows}
    write_json(output / "summary.json", summary)
    return summary


def development_pairs(path: Path, per_identity: int) -> tuple[list[tuple[str, Record, Record, bool]], dict[str, int]]:
    """Build proxy W6 cases from repeated license-and-address observations."""

    rows = read_export(path)
    by_identity: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    by_name: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        license_id, address = row["license_"].strip(), normalized(row["address"])
        name = normalized(row["dba_name"])
        if license_id.isdecimal() and int(license_id) > 0 and address and name:
            by_identity[row["restaurant_group"], license_id, address].append(row)
    pairs = []
    used = set()

    def record(row: dict[str, str], source: str) -> Record:
        return Record(f"{DATASET}:{row['inspection_id']}", "outlets", source, {
            "outlet_id": row["license_"].strip(), "outlet_name": row["aka_name"] or row["dba_name"],
            "address": row["address"], "city": row["city"], "pincode": row["zip"],
        })

    def add(left: dict[str, str], right: dict[str, str], same_license: bool) -> None:
        group = f"chicago:{left['restaurant_group']}"
        pairs.append((group, record(left, f"{DATASET}:observation"), record(right, f"{DATASET}:reference"), same_license))
        used.update((left["inspection_id"], right["inspection_id"]))

    for observations in by_identity.values():
        ordered = sorted(observations, key=lambda row: (row["inspection_date"], row["inspection_id"]))
        reference = ordered[0]
        prior_name = normalized(reference["aka_name"] or reference["dba_name"])
        candidates = sorted(ordered[1:], key=lambda row: (
            normalized(row["aka_name"] or row["dba_name"]) == prior_name, row["inspection_date"], row["inspection_id"]
        ))
        for observation in candidates[:per_identity]:
            add(observation, reference, True)
        by_name[normalized(reference["dba_name"])].append(reference)

    for candidates in by_name.values():
        ordered = sorted(candidates, key=lambda row: (row["license_"], row["inspection_id"]))
        for left, right in pairwise(ordered):
            if left["license_"] != right["license_"] and normalized(left["address"]) != normalized(right["address"]):
                add(left, right, False)

    counts = Counter("positive_pairs" if is_match else "cannot_link_pairs" for _, _, _, is_match in pairs)
    return pairs, {"input_rows": len(rows), "unique_rows_in_pairs": len(used), **dict(counts)}


def main() -> None:
    """Partition the downloaded source export according to the scale profile."""

    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/training_400k.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    real = config["real"]
    result = prepare(Path(real["source"]), Path(real["output"]), seed=config["seed"], fit=real["fit_fraction"],
                     calibration=real["calibration_fraction"], validation=real["validation_fraction"],
                     minimum_fit_rows=real["minimum_fit_rows"], expected_sha256=real["source_sha256"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
