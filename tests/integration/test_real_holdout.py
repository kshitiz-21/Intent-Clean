"""Prepare a real-holdout review template without requiring a download."""

import csv
import hashlib
from pathlib import Path

import pytest

from training import real_holdout


def test_holdout_sample_is_reproducible_and_unlabeled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "raw"
    source.mkdir()
    transactions = source / "Transactions.csv"
    with transactions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Outlet", "ReceiptNumber", "Date", "Time", "TotalAmount"])
        for outlet in ("SHOP001", "SHOP002", "SHOP003"):
            for receipt in range(20):
                writer.writerow([outlet, f"{receipt:04d}", "2025-01-05", "12:01:00", "10000"])
    products = source / "Products.csv"
    products.write_text("ProductId,ProductName\n001,Tea\n", encoding="utf-8")
    digests = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (transactions, products)}
    monkeypatch.setattr(real_holdout, "TRANSACTIONS_SHA256", digests[transactions])
    monkeypatch.setattr(real_holdout, "PRODUCTS_SHA256", digests[products])
    target, repeat = tmp_path / "review", tmp_path / "repeat"
    summary = real_holdout.prepare_holdout(source, target, seed=42)
    assert summary == real_holdout.prepare_holdout(source, repeat, seed=42)
    review_file = target / "review_template.csv"
    assert review_file.read_bytes() == (repeat / review_file.name).read_bytes()
    assert summary["review_status"] == "unlabeled"
    assert summary["sample_by_outlet"] == {"SHOP001": 17, "SHOP002": 17, "SHOP003": 16}
    receipts = summary["source_files"]["Transactions.csv"]
    assert receipts["input_rows"] == receipts["parsed_rows"] == 60
    assert receipts["quarantined_rows"] == 0
    with review_file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({row["row_id"] for row in rows}) == len(rows) == 50
    assert all(not row["expected_action"] and not row["evidence"] for row in rows)
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in digests.items())
    with pytest.raises(FileExistsError):
        real_holdout.prepare_holdout(source, target, seed=42)


def test_holdout_rejects_a_changed_input(tmp_path: Path) -> None:
    (tmp_path / "Products.csv").write_text("changed", encoding="utf-8")
    output = tmp_path / "review"
    with pytest.raises(ValueError, match="published version 2 SHA-256"):
        real_holdout.prepare_holdout(tmp_path, output)
    assert not output.exists()
