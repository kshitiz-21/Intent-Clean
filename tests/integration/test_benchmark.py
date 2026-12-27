"""Verify split isolation and reconstruct every dirty source from its manifest."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from training.corrupt import RATES
from training.generate import DEFAULT_SEED, build, generate
from training.split import split_groups


def _digest_tree(root: Path) -> dict[Path, str]:
    return {file.relative_to(root): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in root.rglob("*") if file.is_file()}


def _read_csv(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = {row["row_id"]: row for row in reader}
        assert reader.fieldnames is not None
        return reader.fieldnames, rows


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("benchmark") / "run"
    build(root, seed=DEFAULT_SEED, split_seed=DEFAULT_SEED + 1, corruption_seed=DEFAULT_SEED + 2)
    return root


def test_same_seeds_reproduce_the_entire_output(benchmark: Path, tmp_path: Path) -> None:
    repeat = tmp_path / "same-seed"
    build(repeat, seed=DEFAULT_SEED, split_seed=DEFAULT_SEED + 1, corruption_seed=DEFAULT_SEED + 2)
    assert _digest_tree(benchmark) == _digest_tree(repeat)


def test_entities_sources_groups_and_gold_pairs_stay_within_splits(benchmark: Path) -> None:
    owners: dict[tuple[str, str], str] = {}
    summary = json.loads((benchmark / "summary.json").read_text(encoding="utf-8"))
    names = ("train", "validation", "test")
    assert [len(summary["groups"][name]) for name in names] == [6, 2, 2]
    assert len({group for groups in summary["groups"].values() for group in groups}) == 10
    assert [summary["clean_rows"][name]["orders"] for name in names] == [6000, 2000, 2000]
    for split in names:
        for file in (benchmark / "clean" / split).rglob("*.csv"):
            _, rows = _read_csv(file)
            for row in rows.values():
                for field in ("row_id", "source_id", "order_key", "outlet_id", "brand_id", "venue_id"):
                    if value := row.get(field):
                        assert owners.setdefault((field, value), split) == split
        gold_file = benchmark / "scenarios" / "05pct" / split / "gold.json"
        gold = json.loads(gold_file.read_text(encoding="utf-8"))
        for kind in ("duplicate_pairs", "outlet_matches", "conflicts", "legitimate_anomalies"):
            for label in gold[kind]:
                if label.get("reason") != "repeated_export":
                    assert all(owners["row_id", identifier] == split for identifier in label["row_ids"])


def test_split_rejects_cross_group_relationships() -> None:
    groups = generate()
    foreign_order = groups[0].files[("site-01-orders", "orders")][0]["order_key"]
    groups[1].files[("site-02-orders", "order_items")][0]["order_key"] = foreign_order
    with pytest.raises(ValueError, match="order_key .* spans groups"):
        split_groups(groups, 123)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
@pytest.mark.parametrize("rate", RATES)
def test_manifest_exactly_describes_dirty_output(benchmark: Path, split: str, rate: int) -> None:
    taxonomy_path = Path(__file__).resolve().parents[2] / "config" / "rules.yaml"
    taxonomy = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8"))["issue_codes"]
    summary = json.loads((benchmark / "summary.json").read_text(encoding="utf-8"))
    scenario = next(item for item in summary["scenarios"] if item["split"] == split and item["rate_percent"] == rate)
    assert len({item["seed"] for item in summary["scenarios"]}) == 9
    root = benchmark / "scenarios" / f"{rate:02d}pct" / split
    clean = benchmark / "clean" / split
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    gold = json.loads((root / "gold.json").read_text(encoding="utf-8"))
    assert {taxonomy[entry["issue_code"]] for entry in manifest} == {f"W{i}" for i in range(1, 9)}
    assert {entry["seed"] for entry in manifest} == {scenario["seed"]}
    assert all(scenario["events_by_issue"][code] == max(1, (eligible * rate + 50) // 100)
               for code, eligible in scenario["eligible_by_issue"].items())
    by_file: dict[str, list[dict]] = {}
    for entry in manifest:
        by_file.setdefault(entry["file"], []).append(entry)
    assert set(by_file) <= {file.relative_to(clean).as_posix() for file in clean.rglob("*.csv")}
    assert {file.relative_to(clean) for file in clean.rglob("*.csv")} == {
        file.relative_to(root / "data") for file in (root / "data").rglob("*.csv")
    }

    all_rows = {}
    actual_events = Counter()
    for file in clean.rglob("*.csv"):
        relative = file.relative_to(clean).as_posix()
        clean_fields, expected_rows = _read_csv(file)
        dirty_fields, dirty_rows = _read_csv(root / "data" / relative)
        all_rows.update(dirty_rows)
        expected_fields = clean_fields.copy()
        rows_inserted: set[str] = set()
        coordinates = set()
        for entry in by_file.get(relative, []):
            field, row_id = entry["field"], entry["row_id"]
            coord = (entry["operation"], row_id, field)
            assert coord not in coordinates
            coordinates.add(coord)
            dirty_value, gold_value = entry["corrupted_value"], entry["gold_value"]
            if entry["operation"] == "header":
                position = clean_fields.index(field)
                assert field == gold_value and dirty_fields[position] == dirty_value
                expected_fields[position] = dirty_value
            elif entry["operation"] == "insert":
                assert gold_value is None and row_id not in expected_rows
                assert dirty_rows[row_id][dirty_fields[clean_fields.index(field)]] == dirty_value
            else:
                assert expected_rows[row_id][field] == gold_value and dirty_value != gold_value
                assert dirty_rows[row_id][dirty_fields[clean_fields.index(field)]] == dirty_value
                expected_rows[row_id][field] = dirty_value
            if entry["operation"] != "insert" or row_id not in rows_inserted:
                actual_events[entry["issue_code"]] += 1
            if entry["operation"] == "insert":
                rows_inserted.add(row_id)
        for entry in by_file.get(relative, []):
            if entry["operation"] == "insert":
                expected_rows.setdefault(entry["row_id"], {})[entry["field"]] = entry["corrupted_value"]
        assert expected_fields == dirty_fields
        assert expected_rows == {
            row_id: {original: row[header] for original, header in zip(clean_fields, dirty_fields, strict=True)}
            for row_id, row in dirty_rows.items()
        }
    assert actual_events == scenario["events_by_issue"]
    assert any(label["duplicate"] for label in gold["duplicate_pairs"])
    assert any(not label["duplicate"] for label in gold["duplicate_pairs"])
    assert any(not label["same_outlet"] for label in gold["outlet_matches"])
    assert any(label["conflict"] for label in gold["conflicts"])
    for label in gold["legitimate_anomalies"]:
        row = all_rows[label["row_ids"][0]]
        assert row.get("gross_amount", row.get("Total_Sales")) == label["value"]
    assert any(label["source_field"] == "Total_Sales" and label["canonical_field"] == "gross_amount"
               for label in gold["schema_mappings"])
