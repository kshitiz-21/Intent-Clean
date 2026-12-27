"""Partition-scoped detection examples and separate adjudication labels."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Literal

from src.profile import Candidate, Key, Profiler, RawRow, Source, read_sources
from training.corrupt import RATES
from training.real_development import CUISINES, LOCATIONS, _restaurant_group

Partition = Literal["train", "validation"]
Event = tuple[str, Key]


@dataclass(frozen=True, slots=True)
class Examples:
    """Input observations and external truth for one scenario."""

    candidates: list[Candidate]
    groups: list[str]
    positives: set[Event]
    eligible_codes: frozenset[str]
    genuine_flags: set[Event]
    profile_seconds: float
    input_rows: int


def _partition(value: Partition) -> None:
    if value not in {"train", "validation"}:
        raise ValueError("Phase 2 can only open train and validation partitions")


def _partition_directory(root: Path, *parts: str) -> Path:
    expected = root.resolve().joinpath(*parts)
    if expected.resolve() != expected:
        raise ValueError("Phase 2 partitions must not redirect to another location")
    return expected


def _local(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"Phase 2 data cannot be read through a symbolic link: {path}")
    return path


def _pair(ids: list[str], field: str) -> Key:
    return ("pair", *sorted(ids), field)


def _synthetic_truth(root: Path) -> tuple[set[Event], set[Event]]:
    manifest = json.loads(_local(root / "manifest.json").read_text(encoding="utf-8"))
    gold = json.loads(_local(root / "gold.json").read_text(encoding="utf-8"))
    positives: set[Event] = set()
    cell_events: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for entry in manifest:
        code, operation = entry["issue_code"], entry["operation"]
        if operation == "header":
            positives.add((code, ("header", entry["file"], entry["field"])))
        elif operation == "cell" and code != "CONFLICT_ORDER_STATUS":
            positives.add((code, ("cell", entry["row_id"], entry["field"])))
            cell_events[entry["row_id"]].append((code, entry["field"]))
    bad_versions = set()
    for label in gold["conflicts"]:
        if label["conflict"]:
            positives.add(("CONFLICT_ORDER_STATUS", _pair(label["row_ids"], "status")))
            bad_versions.add(label["row_ids"][-1])
    # Overlapping export pairs and replays identify the same source transaction.
    # Preserve the contaminated status version as conflict evidence only.
    graph: dict[str, set[str]] = defaultdict(set)
    replays: dict[str, list[str]] = defaultdict(list)
    for label in gold["duplicate_pairs"]:
        if label["duplicate"]:
            left, right = label["row_ids"]
            graph[left].add(right)
            graph[right].add(left)
            if label["reason"] == "repeated_export":
                replays[left].append(right)
                for code, field in cell_events[left]:
                    positives.add((code, ("cell", right, field)))
    for label in gold["conflicts"]:
        if label["conflict"]:
            primary, observation = label["row_ids"]
            for replay in replays[primary]:
                positives.add(("CONFLICT_ORDER_STATUS", _pair([replay, observation], "status")))
    seen: set[str] = set()
    genuine_fields = {label["row_ids"][0]: label["field"] for label in gold["legitimate_anomalies"]}
    genuine = {("ANOMALY_AMOUNT_SPIKE", ("cell", identifier, field))
               for identifier, field in genuine_fields.items()}
    for start in graph:
        if start in seen:
            continue
        pending = [start]
        component = []
        linked = []
        seen.add(start)
        while pending:
            current = pending.pop()
            linked.append(current)
            if current not in bad_versions:
                component.append(current)
            for neighbor in graph[current] - seen:
                seen.add(neighbor)
                pending.append(neighbor)
        ordered = sorted(component)
        for index, left in enumerate(ordered):
            for right in ordered[index + 1:]:
                positives.add(("DUPLICATE_EXPORT_ROW", ("pair", left, right, "external_order_id")))
        if fields := {genuine_fields[row] for row in linked if row in genuine_fields}:
            genuine.update(("ANOMALY_AMOUNT_SPIKE", ("cell", row, field)) for row in linked for field in fields)
    return positives, genuine


def synthetic_examples(root: Path, partition: Partition, rate: int, profiler: Profiler) -> Examples:
    """Build one synthetic scenario with no path to either test dataset."""

    _partition(partition)
    if rate not in RATES:
        raise ValueError("Unsupported Phase 2 corruption rate")
    directory = _partition_directory(root, "scenarios", f"{rate:02d}pct", partition)
    data = _partition_directory(directory, "data")
    start = perf_counter()
    groups: dict[str, list[Source]] = defaultdict(list)
    for source_dir in sorted(data.iterdir()):
        if not _local(source_dir).is_dir():
            continue
        # The generator's explicit site group is used only for grouping.
        site, separator, ordinal_and_source = source_dir.name.partition("-")
        ordinal, separator2, _ = ordinal_and_source.partition("-")
        if site != "site" or not separator or not separator2 or not ordinal.isdecimal():
            raise ValueError(f"Unknown synthetic source group: {source_dir.name}")
        group = f"synthetic:{site}-{ordinal}"
        for file in sorted(source_dir.glob("*.csv")):
            groups[group].extend(read_sources(_local(file), source_key=file.relative_to(data).as_posix(),
                                              benchmark_ids=True,
                                              settlement_grain="payout"))
    if not groups:
        raise ValueError(f"No synthetic sources in {data}")
    observations, affiliations = [], []
    for group, batch in sorted(groups.items()):
        candidates = profiler.build(batch).candidates
        observations.extend(candidates)
        affiliations.extend([group] * len(candidates))
    runtime = perf_counter() - start
    truth, genuine = _synthetic_truth(directory)
    return Examples(observations, affiliations, truth, frozenset(profiler.settings.rules["issue_codes"]),
                    genuine, runtime, sum(len(source.rows) for batch in groups.values() for source in batch))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with _local(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def uci_examples(root: Path, partition: Partition, rate: int, seed: int, profiler: Profiler) -> Examples:
    """Create controlled name variants only at independently verified UCI links."""

    _partition(partition)
    if rate not in RATES:
        raise ValueError("Unsupported Phase 2 corruption rate")
    directory = _partition_directory(root, partition)
    start = perf_counter()
    venues = {row["row_id"]: row for row in _read_csv(directory / LOCATIONS)}
    cuisines = {row["row_id"]: row for row in _read_csv(directory / CUISINES)}
    labels = json.loads(_local(directory / "source_labels.json").read_text(encoding="utf-8"))
    # Source coordinates establish links independently of the label file.
    venue_by_place = {row["placeID"]: row for row in venues.values()}
    verified = {(record["cuisine_row_id"], record["location_row_id"]) for record in labels["place_links"]}
    source_links = {
        identifier: venue_by_place[cuisine["placeID"]]
        for identifier, cuisine in cuisines.items() if cuisine["placeID"] in venue_by_place
    }
    if verified != {(identifier, place["row_id"]) for identifier, place in source_links.items()}:
        raise ValueError("UCI link labels do not match the source placeID relationships")
    links = {identifier: place for identifier, place in source_links.items() if place["name"].strip()}
    if not links:
        raise ValueError("UCI development partition has no verified links")
    count = max(1, (rate * len(links) + 50) // 100)
    rng = Random(f"{seed}:{partition}:{rate}")
    changed = set(rng.sample(sorted(links), count))
    locations: dict[str, list[RawRow]] = defaultdict(list)
    listings: dict[str, list[RawRow]] = defaultdict(list)
    for row in venues.values():
        group = f"uci:{_restaurant_group(row)}"
        locations[group].append(RawRow(row["row_id"], {"outlet_id": row["placeID"], "outlet_name": row["name"]}))
    positives: set[Event] = set()
    for identifier, place in links.items():
        name = place["name"]
        group = f"uci:{_restaurant_group(place)}"
        if identifier in changed:
            name = f"{name} & Cocina"
            positives.add(("OUTLET_NAME_ALIAS", ("cell", identifier, "outlet_name")))
        listings[group].append(RawRow(identifier, {
            "outlet_id": cuisines[identifier]["placeID"], "outlet_name": name,
            "cuisine": cuisines[identifier]["Rcuisine"],
        }))
    observations, affiliations = [], []
    for group, rows in sorted(locations.items()):
        batch = [
            Source("uci-location-reference", "outlets", ("outlet_id", "outlet_name"), tuple(rows)),
            Source("uci-cuisine-observation", "listings", ("outlet_id", "outlet_name", "cuisine"), tuple(listings[group])),
        ]
        candidates = profiler.build(batch).candidates
        observations.extend(candidates)
        affiliations.extend([group] * len(candidates))
    return Examples(observations, affiliations, positives, frozenset({"OUTLET_NAME_ALIAS"}), set(),
                    perf_counter() - start, len(venues) + len(links))
