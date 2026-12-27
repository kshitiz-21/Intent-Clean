"""Prepare real bakery transaction lines for independent development use."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from hashlib import file_digest
import json
from itertools import pairwise
from pathlib import Path

import yaml

from src.workers import Record, SourcePolicy
from training.generate import write_csv, write_json
from training.worker_data import Example

DATASET = "kaggle-bread-basket-v1"
FORMAT = "%d-%m-%Y %H:%M"
ORDER_POLICY = SourcePolicy(date_order="dmy")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not {"Transaction", "Item", "date_time"}.issubset(reader.fieldnames or ()):
            raise ValueError("Unexpected Bread Basket headings")
        return list(reader)


def _receipts(rows: list[dict[str, str]]) -> dict[str, datetime]:
    result = {}
    for row in rows:
        identifier = row["Transaction"].strip()
        timestamp = datetime.strptime(row["date_time"].strip(), FORMAT)
        if not identifier or result.setdefault(identifier, timestamp) != timestamp:
            raise ValueError("A Bread Basket receipt has inconsistent date/time metadata")
    return result


def prepare(source: Path, output: Path, expected_sha256: str) -> dict[str, object]:
    """Split whole receipts by successive ISO weeks before building cases."""

    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError("Bread Basket source snapshot hash mismatch")
    rows = _rows(source)
    receipts = _receipts(rows)
    week_by_id = {identifier: stamp.strftime("%G-W%V") for identifier, stamp in receipts.items()}
    weeks = sorted(set(week_by_id.values()))
    if len(weeks) < 8:
        raise ValueError("Need at least eight source weeks to form development partitions")
    fit_end, cal_end = round(0.70 * len(weeks)), round(0.85 * len(weeks))
    partitions = {"fit": weeks[:fit_end], "calibration": weeks[fit_end:cal_end], "validation": weeks[cal_end:]}
    summary = {"dataset": DATASET, "source_sha256": digest, "currency": None, "dates": "dd-mm-yyyy hh:mm",
               "raw_line_rows": len(rows), "raw_receipts": len(receipts), "partitions": {}}
    output.mkdir(parents=True, exist_ok=False)
    for partition, members in partitions.items():
        data = [row for row in rows if week_by_id[row["Transaction"].strip()] in members]
        write_csv(output / f"{partition}.csv", data, tuple(rows[0]))
        summary["partitions"][partition] = {"rows": len(data), "receipts": len({row["Transaction"] for row in data}),
                                            "weeks": members}
    write_json(output / "summary.json", summary)
    return summary


def development_examples(path: Path, format_worker, duplicate_worker) -> tuple[dict[str, list[Example]], dict[str, int]]:
    """Label real date parsing and conservative distinct-receipt controls."""

    rows = _rows(path)
    receipts = _receipts(rows)
    by_day = defaultdict(list)
    examples = {"W2": [], "W5": []}
    for identifier, stamp in sorted(receipts.items(), key=lambda item: (item[1], item[0])):
        record = Record(f"{DATASET}:receipt:{identifier}", "orders", DATASET, {
            "external_order_id": identifier, "order_namespace": f"{DATASET}:edinburgh",
            "outlet_id": DATASET, "channel": "online", "placed_at": stamp.strftime(FORMAT),
        })
        group = f"{DATASET}:{stamp.strftime('%G-W%V')}"
        expected = stamp.isoformat(timespec="minutes")
        case = format_worker.case(record, "placed_at", ORDER_POLICY)
        if not case or not any(choice.safe and choice.value == expected for choice in case.choices):
            raise ValueError("Bread Basket approved date parser failed its source-grounded control")
        examples["W2"].append(Example(case, group, expected, True))
        by_day[stamp.date()].append((stamp, record, group))

    for ordered in by_day.values():
        for (earlier, left, _), (later, right, group) in pairwise(ordered):
            if (later - earlier).total_seconds() > 300:
                continue
            # These are separate receipt numbers. Retain the missing status and price fields.
            case = duplicate_worker.case(right, "external_order_id", ORDER_POLICY, peers=((left, ORDER_POLICY),))
            if case is not None:
                examples["W5"].append(Example(case, group, None, False))
    return examples, {"input_item_lines": len(rows), "receipts": len(receipts),
                      "date_cases": len(examples["W2"]), "distinct_receipt_controls": len(examples["W5"])}


def main() -> None:
    """Prepare the local Bread Basket export for the configured experiment."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/training_pos_400k.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["pos"]
    result = prepare(Path(config["source"]), Path(config["output"]), config["source_sha256"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
