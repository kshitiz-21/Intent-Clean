"""Prepare the versioned Mendeley POS export for offline human review."""

import argparse
import csv
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from src.ingest import SourceRow, ingest
from training.generate import write_csv, write_json

SOURCE_ID = "mendeley-kcgf45y24m-v2"
DOI = "10.17632/kcgf45y24m.2"
SAMPLE_SIZE = 50
DEFAULT_SEED = 20260406
TRANSACTIONS_SHA256 = "36f2412969f8241e72b5f3eb395e5af13a7ba042de1e6ecdbe32bee23723ef90"
PRODUCTS_SHA256 = "09e3d91530797fb0c2c5a214f5660a6e2235521b1cf332382343c75e7708d047"
# Use the publisher's column definitions only to identify the order grain.
# The original Date and Time columns remain separate strings.
ORDER_HEADER_HINTS = {"ReceiptNumber": "external_order_id", "Date": "placed_at"}


def _product_reference(path: Path) -> tuple[str, int]:
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != PRODUCTS_SHA256:
        raise ValueError("Products.csv does not match the published version 2 SHA-256")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return digest, sum(1 for _ in csv.DictReader(stream))


def prepare_holdout(source: Path, output: Path, *, seed: int = DEFAULT_SEED) -> dict[str, object]:
    """Verify source files and stage a reproducible review sample."""

    if output.exists():
        raise FileExistsError(output)
    products_digest, product_count = _product_reference(source / "Products.csv")
    result = ingest(
        source / "Transactions.csv", source_id=SOURCE_ID, declared_table="orders",
        header_hints=ORDER_HEADER_HINTS,
    )
    if result.source_file_hash != TRANSACTIONS_SHA256:
        raise ValueError("Transactions.csv does not match the published version 2 SHA-256")
    sheet, = result.sheets
    if sheet.table != "orders":
        raise ValueError(f"Could not stage transaction rows ({sheet.grain_problem})")

    by_outlet: dict[str, list[SourceRow]] = defaultdict(list)
    for row in sheet.parsed:
        by_outlet[row.values["Outlet"]].append(row)
    if not by_outlet:
        raise ValueError("The holdout has no parsed orders")
    per_outlet, remainder = divmod(SAMPLE_SIZE, len(by_outlet))
    rng = Random(seed)
    sample = []
    sample_counts = {}
    for index, (outlet, rows) in enumerate(sorted(by_outlet.items())):
        count = per_outlet + (index < remainder)
        sample_counts[outlet] = count
        for row in sorted(rng.sample(rows, count), key=lambda item: item.source_row):
            sample.append({
                "row_id": row.row_id, "source_row": str(row.source_row), "outlet": outlet,
                "field": "", "issue_code": "", "expected_action": "", "expected_value": "", "evidence": "",
            })

    summary = {
        "dataset": SOURCE_ID,
        "doi": DOI,
        "purpose": "real_holdout",
        "review_status": "unlabeled",
        "sample_seed": seed,
        "sample_by_outlet": sample_counts,
        "source_files": {
            "Transactions.csv": {
                "sha256": result.source_file_hash,
                "input_rows": result.n_input,
                "parsed_rows": result.n_parsed,
                "quarantined_rows": result.n_quarantined,
                "parsed_by_outlet": {outlet: len(by_outlet[outlet]) for outlet in sorted(by_outlet)},
            },
            "Products.csv": {"sha256": products_digest, "reference_rows": product_count},
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "review"
        write_csv(staged / "review_template.csv", sample, tuple(sample[0]))
        write_json(staged / "summary.json", summary)
        staged.rename(output)
    return summary


def main() -> None:
    """Build the review files from already-downloaded source data."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw") / SOURCE_ID)
    parser.add_argument("--output", type=Path, default=Path("data/holdout") / SOURCE_ID)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        prepare_holdout(args.source, args.output, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared {SAMPLE_SIZE} transactions for review at {args.output}")


if __name__ == "__main__":
    main()
