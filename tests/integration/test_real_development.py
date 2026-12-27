"""Check the real development split with small local stand-ins for the UCI files."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from training import real_development as development


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_development_keeps_ids_names_and_source_links_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "raw"
    source.mkdir()
    locations = source / development.LOCATIONS
    locations.write_text(
        'placeID,name,address\n001,Café Uno,"First\nStreet"\n002,CAFÉ  UNO,Second Street\n'
        '003,Bistro,Third Street\n004,Tea Shop,Fourth Street\n005,Kitchen,Fifth Street\n',
        encoding="cp1252",
    )
    cuisines = source / development.CUISINES
    cuisines.write_text("placeID,Rcuisine\n001,Bakery\n002,Cafe\n004,Tea\n999,Other\n", encoding="utf-8")
    sources = {
        path.name: (codec, hashlib.sha256(path.read_bytes()).hexdigest())
        for path, codec in ((locations, "cp1252"), (cuisines, "utf-8-sig"))
    }
    monkeypatch.setattr(development, "SOURCES", sources)
    target, repeated = tmp_path / "development", tmp_path / "repeat"
    summary = development.prepare_development(source, target, seed=15)
    assert summary == development.prepare_development(source, repeated, seed=15)
    assert summary["excluded_cuisine_rows_without_location"] == 1
    assert (target / "summary.json").read_bytes() == (repeated / "summary.json").read_bytes()

    by_split: dict[str, dict[str, dict[str, str]]] = {}
    for split in ("train", "validation"):
        root = target / split
        places = {row["placeID"]: row for row in _rows(root / development.LOCATIONS)}
        cuisine_rows = _rows(root / development.CUISINES)
        by_split[split] = places
        assert set(places) >= {row["placeID"] for row in cuisine_rows}
        source_labels = json.loads((root / "source_labels.json").read_text(encoding="utf-8"))
        assert {(item["location_row_id"], item["cuisine_row_id"]) for item in source_labels["place_links"]} == {
            (places[row["placeID"]]["row_id"], row["row_id"]) for row in cuisine_rows
        }
        for path in root.iterdir():
            assert path.read_bytes() == (repeated / split / path.name).read_bytes()
        if "001" in places:
            assert "002" in places
            assert places["001"]["name"] == "Café Uno" and places["001"]["address"] == "First\nStreet"
            assert places["002"]["source_row"] == "4"
    assert not (by_split["train"].keys() & by_split["validation"].keys())
    assert by_split["train"].keys() | by_split["validation"].keys() == {"001", "002", "003", "004", "005"}
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == sources[path.name][1]
               for path in (locations, cuisines))


def test_development_rejects_unpinned_source(tmp_path: Path) -> None:
    (tmp_path / development.LOCATIONS).write_text("changed", encoding="utf-8")
    target = tmp_path / "derived"
    with pytest.raises(ValueError, match="does not match the pinned UCI source"):
        development.prepare_development(tmp_path, target)
    assert not target.exists()
