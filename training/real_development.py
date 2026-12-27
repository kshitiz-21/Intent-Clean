"""Prepare the UCI restaurant tables for offline training and validation."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unicodedata import normalize

from training.generate import Row, write_csv, write_json

DATASET = "uci-restaurant-232"
DOI = "10.24432/C5DP41"
DEFAULT_SEED = 20260407
LOCATIONS = "geoplaces2.csv"
CUISINES = "chefmozcuisine.csv"
SOURCES = {
    LOCATIONS: ("cp1252", "b92bbd60eb0660d6580e0a0c945dd5668ba8d39eef7959997e34ee0eb9912220"),
    CUISINES: ("utf-8-sig", "70fb1c59250039f00792b49d1c38e64c424935288f10564c463797dc828d533a"),
}


def _read_source(path: Path) -> tuple[list[Row], str]:
    encoding, expected_digest = SOURCES[path.name]
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_digest:
        raise ValueError(f"{path.name} does not match the pinned UCI source file")
    reader = csv.reader(StringIO(raw.decode(encoding), newline=""), strict=True)
    fields = next(reader, [])
    if "placeID" not in fields:
        raise ValueError(f"Missing placeID column in {path.name}")
    rows = []
    while True:
        source_row = reader.line_num + 1
        cells = next(reader, None)
        if cells is None:
            break
        if len(cells) != len(fields):
            raise ValueError(f"Invalid source record in {path.name} at line {source_row}")
        row = dict(zip(fields, cells, strict=True))
        if not row["placeID"].strip():
            raise ValueError(f"Missing placeID in {path.name} at line {source_row}")
        row_id = sha256(f"{digest}:{source_row}".encode()).hexdigest()
        rows.append({
            "row_id": row_id, "source_id": f"{DATASET}:{path.name}", "source_row": str(source_row),
            "source_file_hash": digest, **row,
        })
    return rows, digest


def _restaurant_group(row: Row) -> str:
    name = " ".join(normalize("NFKC", row["name"]).casefold().split())
    return f"name:{name}" if name not in {"", "?"} else f"place:{row['placeID']}"


def prepare_development(source: Path, output: Path, *, seed: int = DEFAULT_SEED) -> dict[str, object]:
    """Write restaurant-grouped development splits and source-backed links."""

    if output.exists():
        raise FileExistsError(output)
    locations, locations_digest = _read_source(source / LOCATIONS)
    cuisines, cuisines_digest = _read_source(source / CUISINES)
    location_by_id = {row["placeID"]: row for row in locations}
    if len(location_by_id) != len(locations):
        raise ValueError("Expected one location row per placeID")
    groups: dict[str, list[str]] = defaultdict(list)
    for row in locations:
        groups[_restaurant_group(row)].append(row["placeID"])
    group_keys = sorted(groups)
    if len(group_keys) < 2:
        raise ValueError("Development requires at least two restaurant groups")
    Random(seed).shuffle(group_keys)
    validation_count = max(1, (len(group_keys) + 2) // 5)
    partitions = {"train": group_keys[validation_count:], "validation": group_keys[:validation_count]}
    matched_cuisines = [row for row in cuisines if row["placeID"] in location_by_id]

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        for split, members in partitions.items():
            place_ids = {place_id for member in members for place_id in groups[member]}
            place_rows = [row for row in locations if row["placeID"] in place_ids]
            cuisine_rows = [row for row in matched_cuisines if row["placeID"] in place_ids]
            directory = staged / split
            write_csv(directory / LOCATIONS, place_rows, tuple(locations[0]))
            write_csv(directory / CUISINES, cuisine_rows, tuple(cuisines[0]))
            write_json(directory / "source_labels.json", {
                "place_links": [
                    {"location_row_id": location_by_id[row["placeID"]]["row_id"], "cuisine_row_id": row["row_id"],
                     "evidence": "shared_source_place_id"}
                    for row in cuisine_rows
                ],
            })
            counts[split] = {"restaurant_groups": len(members), "locations": len(place_rows),
                             "cuisines": len(cuisine_rows)}
        summary = {
            "dataset": DATASET, "doi": DOI, "purpose": "real_development", "seed": seed,
            "source_files": {
                LOCATIONS: {"sha256": locations_digest, "rows": len(locations)},
                CUISINES: {"sha256": cuisines_digest, "rows": len(cuisines)},
            },
            "excluded_cuisine_rows_without_location": len(cuisines) - len(matched_cuisines),
            "splits": counts,
        }
        write_json(staged / "summary.json", summary)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return summary


def main() -> None:
    """Build the development splits from the two locally downloaded CSVs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw") / DATASET)
    parser.add_argument("--output", type=Path, default=Path("data/development") / DATASET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        summary = prepare_development(args.source, args.output, seed=args.seed)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(summary["splits"])


if __name__ == "__main__":
    main()
