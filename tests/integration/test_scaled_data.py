"""Test scale-specific development preparation without public network access."""

import csv
from pathlib import Path

from training.generate import build
from training.real_inspections import REQUIRED, development_pairs, prepare


def test_synthetic_scale_options_and_development_exclusion(tmp_path: Path) -> None:
    output = tmp_path / "synthetic"
    counts = build(output, seed=101, split_seed=102, corruption_seed=103,
                   site_groups=5, orders_per_outlet=100, rates=(10,), development_only=True)
    assert counts["train"]["orders"] == 600
    assert counts["validation"]["orders"] == 200
    assert sorted(part.name for part in (output / "scenarios" / "10pct").iterdir()) == ["train", "validation"]
    assert not (output / "clean" / "test").exists()


def test_real_inspections_do_not_split_a_license_or_same_address_identity(tmp_path: Path) -> None:
    source = tmp_path / "inspections.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REQUIRED)
        writer.writeheader()
        for position in range(30):
            restaurant = position // 3
            writer.writerow({
                "inspection_id": str(position), "dba_name": f"Cafe {restaurant}", "license_": str(restaurant + 1),
                "facility_type": "Restaurant", "address": f"{restaurant} Maine St", "city": "Chicago",
                "inspection_date": f"2025-01-{position + 1:02}",
            })
    output = tmp_path / "real"
    report = prepare(source, output, seed=42, fit=0.6, calibration=0.2, validation=0.2, minimum_fit_rows=18)
    assert report["input_rows"] == 30
    ownership = {}
    for partition in ("fit", "calibration", "validation"):
        path = output / f"{partition}.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                assert ownership.setdefault(row["license_"], partition) == partition
        cases, counts = development_pairs(path, per_identity=1)
        assert counts["positive_pairs"] == len(cases) == counts["input_rows"] // 3
        assert all(case[3] for case in cases)


def test_bread_basket_keeps_receipts_by_week_and_only_uses_observed_fields(tmp_path: Path) -> None:
    from datetime import datetime, timedelta
    from hashlib import sha256

    from src.profile import Settings
    from src.workers.w2_format import FormatWorker
    from src.workers.w5_duplicates import DuplicateWorker
    from training.real_pos import FORMAT, development_examples, prepare

    source = tmp_path / "bakery.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("Transaction", "Item", "date_time"))
        for index in range(10):
            stamp = datetime(2017, 1, 2, 8, 30) + timedelta(weeks=index)
            writer.writerow((2 * index, "Bread", stamp.strftime(FORMAT)))
            writer.writerow((2 * index, "Tea", stamp.strftime(FORMAT)))
            writer.writerow((2 * index + 1, "Tea", (stamp + timedelta(minutes=1)).strftime(FORMAT)))

    output = tmp_path / "bakery"
    summary = prepare(source, output, sha256(source.read_bytes()).hexdigest())
    assert summary["raw_line_rows"] == 30 and summary["raw_receipts"] == 20
    assert sum(len(part["weeks"]) for part in summary["partitions"].values()) == 10
    settings = Settings.load()
    all_receipts = set()
    for part in ("fit", "calibration", "validation"):
        examples, counts = development_examples(output / f"{part}.csv",
                                                FormatWorker(settings), DuplicateWorker(settings))
        receipts = {item.case.row.id for item in examples["W2"]}
        assert not (receipts & all_receipts)
        all_receipts |= receipts
        assert len(receipts) == counts["receipts"]
        assert all(item.truth.endswith(("T08:30", "T08:31")) for item in examples["W2"])
        assert all(item.truth is None and "gross_amount" not in item.case.row.values for item in examples["W5"])
