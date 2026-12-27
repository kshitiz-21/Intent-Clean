"""Inject deterministic benchmark errors into an isolated clean split."""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from random import Random

import yaml

from training.generate import FileKey, Group, Row, write_csv, write_json

RATES = (5, 10, 20)
CONFIG = Path(__file__).resolve().parents[1] / "config"
Site = tuple[FileKey, Row]
RULES = (
    "SCHEMA_HEADER_ALIAS",
    "FORMAT_CURRENCY_TEXT",
    "MISSING_DELIVERY_MINUTES",
    "SEMANTIC_STATUS_TYPO",
    "DUPLICATE_EXPORT_ROW",
    "OUTLET_NAME_ALIAS",
    "ANOMALY_AMOUNT_SPIKE",
    "CONFLICT_ORDER_STATUS",
)
AMBIGUOUS_DATE = "FORMAT_AMBIGUOUS_DATE"


def _quota(size: int, rate: int) -> int:
    # Rare families still need at least one example in every split and scenario.
    return max(1, (size * rate + 50) // 100) if size else 0


def _choose(
    sites: list[Site], rate: int, rng: Random, batch: Callable[[Site], object] | None = None
) -> list[Site]:
    count = _quota(len(sites), rate)
    if batch is None:
        return rng.sample(sites, count)
    by_batch: dict[object, list[Site]] = defaultdict(list)
    for site in sites:
        by_batch[batch(site)].append(site)
    batches = list(by_batch.values())
    rng.shuffle(batches)
    return [site for related in batches for site in related][:count]


def _source_day(site: Site) -> tuple[FileKey, str, str]:
    key, row = site
    return key, row["outlet_id"], row["placed_at"][:10]


def write_scenario(root: Path, groups: Sequence[Group], rate: int, seed: int) -> dict[str, object]:
    """Write dirty files, a cell-level manifest, and task gold labels."""

    if rate not in RATES:
        raise ValueError(f"Unsupported corruption rate: {rate}")
    rng = Random(seed)
    schema = yaml.safe_load((CONFIG / "schema.yaml").read_text(encoding="utf-8"))
    taxonomy = yaml.safe_load((CONFIG / "rules.yaml").read_text(encoding="utf-8"))["issue_codes"]
    if {taxonomy[code] for code in (*RULES, AMBIGUOUS_DATE)} != {f"W{number}" for number in range(1, 9)}:
        raise ValueError("Corruption codes must cover all eight configured worker families")

    files = {key: rows for group in groups for key, rows in group.files.items()}
    edited = {key: [row.copy() for row in rows] for key, rows in files.items()}
    rows_by_id = {row["row_id"]: row for rows in edited.values() for row in rows}
    aliases: dict[FileKey, dict[str, str]] = defaultdict(dict)
    manifest: list[dict[str, object]] = []
    eligible: Counter[str] = Counter()
    events: Counter[str] = Counter()
    gold: dict[str, list[dict[str, object]]] = defaultdict(list)
    for group in groups:
        for label, values in group.labels.items():
            gold[label].extend(values)
    primary_by_key = {}
    orders: list[Site] = []
    observations: list[Site] = []
    listings: list[Site] = []
    for key, rows in files.items():
        source, table = key
        if table == "orders" and source.endswith("-orders"):
            orders.extend((key, row) for row in rows)
            primary_by_key.update({row["order_key"]: row for row in rows})
        elif table == "orders":
            observations.extend((key, row) for row in rows)
        elif table == "listings":
            listings.extend((key, row) for row in rows)

    def record(
        key: FileKey, row_id: str, field: str, code: str,
        dirty: str, clean: str | None, operation: str = "cell",
    ) -> None:
        manifest.append({
            "seed": seed, "file": f"{key[0]}/{key[1]}.csv", "row_id": row_id,
            "field": field, "issue_code": code, "corrupted_value": dirty,
            "gold_value": clean, "operation": operation,
        })

    def change_cells(
        code: str, field: str, sites: list[Site], transform: Callable[[str], str],
        batch: Callable[[Site], object] | None = None,
    ) -> list[Site]:
        selected = _choose(sites, rate, rng, batch)
        eligible[code] = len(sites)
        events[code] = len(selected)
        for key, original in selected:
            row_id = original["row_id"]
            clean = original[field]
            dirty = transform(clean)
            if dirty == clean:
                raise ValueError(f"{code} did not change {field} on {row_id}")
            rows_by_id[row_id][field] = dirty
            record(key, row_id, field, code, dirty, clean)
        return selected

    # W1 changes the actual source header. Its coordinate is a file/header
    # position and a synthetic header ID, independent of data row IDs.
    w1, w2, w3, w4, w5, w6, w7, w8 = RULES
    schema_sites = sorted({key for key, _ in orders})
    eligible[w1] = len(schema_sites)
    selected_headers = rng.sample(schema_sites, _quota(len(schema_sites), rate))
    events[w1] = len(selected_headers)
    for key in selected_headers:
        aliases[key]["gross_amount"] = "Total_Sales"
        record(key, f"header:{key[0]}/{key[1]}", "gross_amount", w1, "Total_Sales", "gross_amount", "header")

    spike_ids = {label["row_ids"][0] for label in gold["legitimate_anomalies"]}
    normal = [site for site in orders if site[1]["row_id"] not in spike_ids]
    pos_delivered = [site for site in normal if site[1]["channel"] == "pos" and site[1]["status"] == "delivered"]
    change_cells(w2, "gross_amount", [site for site in normal if site[1]["channel"] != "pos"],
                 lambda value: f"INR {value}", _source_day)
    ambiguous_dates = [
        site for site in normal
        if 1 <= int(site[1]["placed_at"][8:10]) <= 12
        and site[1]["placed_at"][8:10] != site[1]["placed_at"][5:7]
    ]
    change_cells(AMBIGUOUS_DATE, "placed_at", ambiguous_dates,
                 lambda value: datetime.fromisoformat(value).strftime("%d/%m/%Y %H:%M:%S%z"), _source_day)
    change_cells(w3, "delivery_minutes", [site for site in orders if site[1]["delivery_minutes"]], lambda _: "")
    change_cells(w4, "status", pos_delivered, lambda _: "delivrd", _source_day)
    change_cells(w6, "outlet_name", listings, lambda value: value.replace(" Kitchen ", " Ktchn "))
    # POS errors and online formatting exercise separate cells.
    change_cells(w7, "gross_amount", pos_delivered, lambda value: f"{int(value.split('.')[0]) * 100}.00")
    conflicts = change_cells(
        w8, "status", [site for site in observations if site[1]["channel"] != "pos"
                       and site[1]["status"] == "delivered"], lambda _: "cancelled",
    )
    conflicted_ids = {row["row_id"] for _, row in conflicts}
    gold["conflicts"] = [
        label for label in gold["conflicts"] if label["row_ids"][-1] not in conflicted_ids
    ]
    for _, row in conflicts:
        primary = primary_by_key[row["order_key"]]
        gold["conflicts"].append({
            "row_ids": [primary["row_id"], row["row_id"]], "field": "status",
            "conflict": True, "gold_value": primary["status"],
            "candidates": {primary["row_id"]: primary["status"], row["row_id"]: "cancelled"},
        })

    # Replay chronological batches within a source/outlet/day. Each added cell
    # is logged, and source rows keep their original business identity.
    duplicate_sites = _choose(orders, rate, rng, _source_day)
    eligible[w5] = len(orders)
    events[w5] = len(duplicate_sites)
    for key, row in duplicate_sites:
        row_id = f"{rng.getrandbits(128):032x}"
        if row_id in rows_by_id:
            raise ValueError("Synthetic duplicate row ID collision")
        duplicate = {**rows_by_id[row["row_id"]], "row_id": row_id}
        rows_by_id[row_id] = duplicate
        edited[key].append(duplicate)
        for name, value in duplicate.items():
            record(key, row_id, name, w5, value, None, "insert")
        gold["duplicate_pairs"].append({
            "row_ids": [row["row_id"], row_id], "duplicate": True, "reason": "repeated_export",
        })

    for key, rows in edited.items():
        source, table = key
        fields = tuple(rows[0])
        renamed = aliases[key]
        headers = tuple(renamed.get(name, name) for name in fields)
        mapped_rows = [{renamed.get(name, name): value for name, value in row.items()} for row in rows] if renamed else rows
        write_csv(root / "data" / source / f"{table}.csv", mapped_rows, headers)
        canonical = set(schema["tables"][table]["fields"]) | set(schema["record_provenance"]["fields"])
        gold["schema_mappings"].extend({
            "file": f"{source}/{table}.csv", "table": table, "source_field": header,
            "canonical_field": field if field in canonical else None,
        } for field, header in zip(fields, headers, strict=True))

    if not all(events[code] for code in (*RULES, AMBIGUOUS_DATE)):
        raise ValueError("Every corruption scenario must exercise all eight worker families")
    write_json(root / "manifest.json", manifest)
    write_json(root / "gold.json", gold)
    return {
        "rate_percent": rate,
        "seed": seed,
        "eligible_by_issue": dict(eligible),
        "events_by_issue": dict(events),
        "manifest_entries": len(manifest),
    }
