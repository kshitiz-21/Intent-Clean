"""Prepare an outlet-disjoint Fodors–Zagat benchmark from supplied pairs."""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from random import Random
import re
import unicodedata
from zipfile import ZipFile

from src.workers.base import same, text_similarity

SEED = 20260419
PARTS = ("train", "validation", "test")
SOURCES = ("1_fodors.csv", "2_zagats.csv")
SUPPLIED = ("gs_train.csv", "gs_val.csv", "gs_test.csv")
INPUT_FILES = ("records.zip", *SUPPLIED)
Key = tuple[int, str]


@dataclass(frozen=True)
class Listing:
    """Allowlisted raw attributes available to feature generation."""

    name: str
    address: str
    city: str
    phone: str
    category: str

    @classmethod
    def from_row(cls, row: Mapping[str, str]) -> "Listing":
        return cls(*(row[name].strip() for name in ("name", "addr", "city", "phone", "type")))


@dataclass(frozen=True)
class Pair:
    """A label and its two lookup keys, separate from the feature view."""

    left: Key
    right: Key
    match: bool


def name_tokens(value: str) -> tuple[str, ...]:
    """Normalize punctuation, case, and accents without fitting on a split."""

    letters = "".join(char for char in unicodedata.normalize("NFKD", value.casefold())
                      if not unicodedata.combining(char))
    return tuple(re.findall(r"[^\W_]+", letters))


def features(left: Listing, right: Listing) -> tuple[float, ...]:
    """Map raw text to W6's existing eight positions without identity features."""

    # The four registry/ID positions stay constant. Neither source supplies a postcode.
    return (0., 0., 0., 0., text_similarity(left.name, right.name),
            text_similarity(left.address, right.address), 0., same(left.city.casefold(), right.city.casefold()))


def read_records(root: Path) -> dict[Key, Listing]:
    records = {}
    with ZipFile(root / "records.zip") as archive:
        for side, name in enumerate(SOURCES):
            with TextIOWrapper(archive.open(f"record_descriptions/{name}"), encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (side, row["subject_id"])
                    if not key[1] or key in records:
                        raise ValueError("Missing or repeated listing lookup key")
                    records[key] = Listing.from_row(row)
    return records


def read_pairs(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        pairs = []
        for row in csv.DictReader(stream):
            label = row["matching"].strip().casefold()
            if label not in {"true", "false"}:
                raise ValueError(f"Unknown pair label in {path.name}")
            pairs.append(Pair((0, row["source_id"]), (1, row["target_id"]), label == "true"))
        return pairs


def split_records(records: Mapping[Key, Listing], pairs: Sequence[Pair], seed: int) -> dict[Key, tuple[str, int]]:
    """Assign positive-link and equal-name components before retaining any pairs."""

    parent = {key: key for key in records}

    def find(key: Key) -> Key:
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a: Key, b: Key) -> None:
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    names = {}
    for key, listing in sorted(records.items()):
        normalized = name_tokens(listing.name)
        if normalized:
            union(key, names.setdefault(normalized, key))
    pair_keys = set()
    for pair in pairs:
        endpoints = pair.left, pair.right
        if pair.left not in records or pair.right not in records or endpoints in pair_keys:
            raise ValueError("Unknown listing key or repeated supplied pair")
        pair_keys.add(endpoints)
        if pair.match:
            union(*endpoints)
    groups = sorted({find(key) for key in records})
    Random(seed).shuffle(groups)
    count = len(groups)
    first, second = round(count * .60), round(count * .80)
    allocation = {group: (PARTS[0 if i < first else 1 if i < second else 2], i)
                  for i, group in enumerate(groups)}
    return {key: allocation[find(key)] for key in sorted(records)}


def partition_pairs(pairs: Sequence[Pair], assignment: Mapping[Key, tuple[str, int]]) -> dict[str, list[Pair]]:
    result = {part: [] for part in PARTS}
    for pair in pairs:
        part = assignment[pair.left][0]
        if part == assignment[pair.right][0]:
            result[part].append(pair)
    return result


def blocked(records: Mapping[Key, Listing], labels: Sequence[Pair]) -> list[Pair]:
    """Block by exact normalized phone or city with a shared name token or street number."""

    positives = {(pair.left, pair.right) for pair in labels if pair.match}
    keys = {}
    for key, listing in records.items():
        name = frozenset(token for token in name_tokens(listing.name) if len(token) >= 4)
        house = re.match(r"^\s*([0-9]+)\b", listing.address)
        phone = "".join(re.findall(r"[0-9]", listing.phone))[-10:]
        keys[key] = (name_tokens(listing.city), name, house[1] if house else "", phone if len(phone) == 10 else "")
    left = sorted(key for key in keys if key[0] == 0)
    right = sorted(key for key in keys if key[0] == 1)
    output = []
    for a in left:
        city_a, name_a, number_a, phone_a = keys[a]
        for b in right:
            city_b, name_b, number_b, phone_b = keys[b]
            city_match = city_a and city_a == city_b
            number_match = number_a and number_a == number_b
            if (phone_a and phone_a == phone_b) or (city_match and (name_a & name_b or number_match)):
                output.append(Pair(a, b, (a, b) in positives))
    return output


def counts(pairs: Sequence[Pair]) -> dict[str, int]:
    positive = sum(pair.match for pair in pairs)
    return {"pairs": len(pairs), "positives": positive, "negatives": len(pairs) - positive}


def _json(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _csv(path: Path, header: tuple[str, ...], rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def prepare(root: Path, output: Path, seed: int) -> dict:
    """Persist and fingerprint the immutable assignment before model fitting."""

    raw = {name: digest(root / name) for name in INPUT_FILES}
    records = read_records(root)
    supplied = {name: read_pairs(root / name) for name in SUPPLIED}
    pairs = [pair for rows in supplied.values() for pair in rows]
    allocation = split_records(records, pairs, seed)
    splits = partition_pairs(pairs, allocation)
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "seed.json", {"seed": seed, "group_fractions": [.60, .20, .20]})
    _csv(output / "assignment.csv", ("side", "record_id", "split", "group"),
         ((side, key, part, group) for (side, key), (part, group) in allocation.items()))
    for part, rows in splits.items():
        _csv(output / f"{part}.csv", ("source_id", "target_id", "matching"),
             ((pair.left[1], pair.right[1], pair.match) for pair in rows))
    if raw != {name: digest(root / name) for name in raw}:
        raise ValueError("Input changed during split creation")
    dropped = [pair for pair in pairs if allocation[pair.left][0] != allocation[pair.right][0]]
    result = {"original": {name: counts(rows) for name, rows in supplied.items()},
              "retained": {part: counts(rows) for part, rows in splits.items()}, "dropped": counts(dropped),
              "group_counts": dict(Counter(part for part, _ in set(allocation.values()))),
              "record_counts": dict(Counter(part for part, _ in allocation.values())),
              "raw_sha256": raw, "split_sha256": {path.name: digest(path) for path in sorted(output.iterdir())}}
    _json(output / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("GS Dataset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
