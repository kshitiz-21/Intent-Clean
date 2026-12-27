"""Score retained pipeline output against the reserved synthetic POS labels."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from decimal import Decimal, InvalidOperation
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3

from src.ingest import ingest
from src.integrate import CandidateSnapshot
from src.profile import Settings
from src.verification_values import temporal
from src.workers import header_id
from training.real_holdout import (ORDER_HEADER_HINTS, SOURCE_ID, TRANSACTIONS_SHA256,
                                   _product_reference)

ROOT = Path("data/synthetic")
OUTPUT = Path("data/final-evaluation")
RATES = ("05", "10", "20")
REPAIR_ACTIONS = {"replace", "typed_shadow", "map_schema", "soft_duplicate", "link_outlet"}
PROVENANCE = {"row_id", "source_id", "source_row", "source_file_hash"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_snapshot(database: sqlite3.Connection, identifier: str) -> CandidateSnapshot:
    """Verify a persisted snapshot before using it for evaluation."""

    encoded, = database.execute("SELECT payload FROM candidate_snapshots WHERE snapshot_id = ?",
                                (identifier,)).fetchone()
    current = CandidateSnapshot.decode(json.loads(encoded))
    if current.id != identifier:
        raise ValueError("Candidate snapshot hash mismatch")
    return current


def parent_counts(candidate: CandidateSnapshot, child_ids: list[str]) -> dict[int, int]:
    """Count the order parents available for the affected foreign-key checks."""

    index = Counter(row.values["order_key"] for key, row in candidate.records.items()
                    if row.table == "orders" and row.source_row is not None and row.values.get("order_key")
                    and not candidate.annotations.get(key, {}).get("duplicate_of"))
    return dict(sorted(Counter(index[candidate.records[key].values.get("order_key", "")]
                               for key in child_ids).items()))


def value_equal(field: str, actual: object, truth: object) -> bool:
    """Compare exact values and explicitly permitted lexical shadows."""

    if actual == truth:
        return True
    if not isinstance(actual, str) or not isinstance(truth, str):
        return False
    if field in {"placed_at", "observed_at", "settlement_date"}:
        return temporal(actual) is not None and temporal(actual) == temporal(truth)
    if field in {"gross_amount", "quantity", "delivery_minutes", "unit_price", "line_total", "discounts",
                 "tax", "net_sales", "refund_amount", "commission", "fee", "payout", "price", "rating",
                 "rating_scale", "rating_count"}:
        try:
            return Decimal(actual) == Decimal(truth)
        except InvalidOperation:
            return False
    return False


def _rows(folder: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(folder.glob("*/*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            for values in reader:
                key = values["row_id"]
                if key in rows:
                    raise ValueError("Repeated benchmark observation ID")
                rows[key] = {"path": str(path.resolve()), "source_row": reader.line_num, "values": values}
    if not rows:
        raise ValueError(f"No benchmark observations in {folder}")
    return rows


def components(pairs: list[dict], label: str) -> dict[str, str]:
    """Combine explicitly labelled positive pairs into gold equivalence classes."""

    parent = {}

    def root(row_id):
        parent.setdefault(row_id, row_id)
        while parent[row_id] != row_id:
            parent[row_id] = parent[parent[row_id]]
            row_id = parent[row_id]
        return row_id

    for item in pairs:
        if item[label]:
            left, right = map(root, item["row_ids"])
            parent[max(left, right)] = min(left, right)
    return {row_id: root(row_id) for row_id in parent}


def evaluate(rate: str, production: Path, *, partition: str = "test") -> dict:
    """Score only retained substantive repairs, with flags and estimates separate."""

    if partition not in {"validation", "test"}:
        raise ValueError("Use the validation or test partition")
    scenario = ROOT / "scenarios" / f"{rate}pct" / partition
    dirty = _rows(scenario / "data")
    clean = _rows(ROOT / "clean" / partition)
    manifest = load_json(scenario / "manifest.json")
    gold = load_json(scenario / "gold.json")
    report = load_json(production / "report.json")
    audit = report["8_audit_trail_and_limits"]["patches"]
    iterations = report["8_audit_trail_and_limits"]["iterations"]
    failures = report["5_hard_gates"]["grain_outlet_integrity"]["evidence"]["errors"]
    children = list({error[0] for error in failures if len(error) == 3 and error[1] == "order_key"
                     and error[2] in {"missing_foreign_key", "ambiguous_foreign_key"}})
    path = (production / "candidate.sqlite").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as database:
        initial_id, final_id = database.execute("SELECT initial, head FROM candidate_jobs").fetchone()
        initial, final = (read_snapshot(database, identifier) for identifier in (initial_id, final_id))
        first_rollback = next((item for item in iterations if item["status"] == "rolled_back"), None)
        parent_diagnostic = {"affected_child_checks": len(children), "retained": parent_counts(final, children)}
        if first_rollback:
            trial = read_snapshot(database, first_rollback["candidate"])
            parent_diagnostic["first_rolled_back_candidate"] = parent_counts(trial, children)
    lookup = {(row["path"], row["source_row"]): key for key, row in dirty.items()}
    identities = {key: lookup[row.source, row.source_row] for key, row in initial.records.items()
                  if row.source_row is not None}
    reversed_ids = {value: key for key, value in identities.items()}
    observed = {(item["row_id"], item["field"]): item for item in manifest if item["operation"] == "cell"}
    by_row = {}
    for (row, field), item in observed.items():
        by_row.setdefault(row, {})[field] = item
    for pair in gold["duplicate_pairs"]:
        if pair["duplicate"] and pair.get("reason") == "repeated_export":
            original, replay = pair["row_ids"]
            for field, item in by_row.get(original, {}).items():
                observed[replay, field] = item
    maps = {(header_id(str((scenario / "data" / item["file"]).resolve()), item["corrupted_value"]),
             "__schema_mapping__"): item for item in manifest if item["operation"] == "header"}
    raw_to_canonical = {(str((scenario / "data" / item["file"]).resolve()), item["corrupted_value"]): item["field"]
                        for item in maps.values()}
    all_gold_mappings = {
        (header_id(str((scenario / "data" / row["file"]).resolve()), row["source_field"]), "__schema_mapping__"):
        row["canonical_field"] for row in gold["schema_mappings"]
    }
    dup = components(gold["duplicate_pairs"], "duplicate")
    outlets = components(gold["outlet_matches"], "same_outlet")
    duplicate_support = len(dup) - len(set(dup.values()))
    needed = Counter(x["issue_code"] for x in (*observed.values(), *maps.values()))
    needed["DUPLICATE_EXPORT_ROW"] = duplicate_support
    positives = Counter()
    applied = Counter()
    false_merges = Counter()
    clean_damage = set()
    flags, estimates = set(), set()
    unknown_repairs = []
    # Retain at most the last audit result for each final coordinate.
    active = {(entry["row_id"], entry["field"]): entry for entry in audit
              if entry["status"] == "applied" and entry["retained_branch"]}
    for (row, field), entry in active.items():
        action, proposed = entry["action"], entry["after"]
        real = identities.get(row)
        if action == "flag_anomaly":
            flags.add(real)
            continue
        if action == "estimate":
            estimates.add(real)
            continue
        if action not in REPAIR_ACTIONS:
            continue
        if action == "map_schema":
            if final.annotations.get(row, {}).get(field) != proposed:
                continue
            if (row, field) in maps:
                applied["SCHEMA_HEADER_ALIAS"] += 1
                positives["SCHEMA_HEADER_ALIAS"] += int(proposed == maps[row, field]["gold_value"])
            elif all_gold_mappings.get((row, field)) != proposed:
                applied["SCHEMA_HEADER_ALIAS"] += 1
            # Correct already-canonical mapping actions are neutral.
        elif action in {"soft_duplicate", "link_outlet"}:
            if final.annotations.get(row, {}).get(field) != proposed:
                continue
            target = identities.get(proposed)
            if action == "soft_duplicate":
                applied["DUPLICATE_EXPORT_ROW"] += 1
                if real in dup and dup[real] == dup.get(target):
                    positives["DUPLICATE_EXPORT_ROW"] += 1
                elif (real in dirty and target in dirty and
                      dirty[real]["values"].get("order_key") != dirty[target]["values"].get("order_key")):
                    false_merges["orders"] += 1
                else:
                    unknown_repairs.append((action, row, proposed))
            elif real in outlets and outlets[real] == outlets.get(target):
                if (real, "outlet_name") in observed:
                    applied["OUTLET_NAME_ALIAS"] += 1
                    positives["OUTLET_NAME_ALIAS"] += 1
            else:
                applied["OUTLET_NAME_ALIAS"] += 1
                if (real in dirty and target in dirty and
                    dirty[real]["values"].get("outlet_id") != dirty[target]["values"].get("outlet_id")):
                    false_merges["outlets"] += 1
                else:
                    unknown_repairs.append((action, row, proposed))
        else:
            if action == "typed_shadow":
                if final.annotations.get(row, {}).get(field) != proposed:
                    continue
                field = field.removesuffix("_typed")
            elif final.records[row].values.get(field) != proposed:
                continue
            obligation = observed.get((real, field))
            if obligation:
                code = obligation["issue_code"]
                applied[code] += 1
                positives[code] += int(value_equal(field, proposed, obligation["gold_value"]))
            else:
                clean_value = clean.get(real, {}).get("values", {}).get(field)
                if clean_value is None:
                    unknown_repairs.append((action, row, field))
                    applied["unlabelled_change"] += 1
                elif not value_equal(field, proposed, clean_value):
                    applied["unrequested_change"] += 1
                    clean_damage.add((real, field))
    scoped_fields = {field for spec in Settings.load().schema["tables"].values() for field in spec["fields"]} - PROVENANCE
    eligible = set()
    for key, reference in clean.items():
        if key not in reversed_ids or key not in dirty:
            continue
        original = dirty[key]
        for name, value in original["values"].items():
            field = raw_to_canonical.get((original["path"], name), name)
            if (field in scoped_fields and (key, field) not in observed and field in reference["values"]
                    and value_equal(field, value, reference["values"][field])):
                eligible.add((key, field))
    damage = len(eligible & clean_damage)
    true, predicted, expected = sum(positives.values()), sum(applied.values()), sum(needed.values())
    retained_verdict = report["1_verdict"]
    return {
        "rate": int(rate), "verdict": retained_verdict["status"], "quality_score": retained_verdict["score"],
        "gates_passed": retained_verdict["gates_passed"], "hard_failures": retained_verdict["hard_failures"],
        "remaining_issue_entries": len(retained_verdict["remaining_issues"]),
        "input_rows": len(dirty), "parsed_rows": len(identities),
        "retained_repair_attempts": predicted, "true_repairs": true, "gold_repair_obligations": expected,
        "repair_precision": true / predicted if predicted else None,
        "repair_recall": true / expected if expected else None,
        "clean_cells": len(eligible), "damaged_clean_cells": damage,
        "damage_rate": damage / len(eligible) if eligible else None,
        "false_order_merges": false_merges["orders"], "false_outlet_merges": false_merges["outlets"],
        "unadjudicated_changes": len(unknown_repairs),
        "per_code": {code: {"gold": needed[code], "attempts": applied[code], "true": positives[code]}
                     for code in sorted(needed.keys() | applied.keys())},
        "anomaly_flags": len(flags), "true_planted_flags": len(flags & {
            row for (row, _), item in observed.items() if item["issue_code"] == "ANOMALY_AMOUNT_SPIKE"}),
        "known_genuine_spikes_flagged": len(flags & {row for item in gold["legitimate_anomalies"] for row in item["row_ids"]}),
        "retained_estimates": len(estimates),
        "staged_substantive_actions": dict(Counter(entry["action"] for entry in audit
                                                 if entry["status"] == "applied" and entry["action"] in REPAIR_ACTIONS)),
        "order_parent_diagnostic": parent_diagnostic,
        "rollbacks": sum(item["status"] == "rolled_back" for item in iterations),
        "patch_accounting": report["4_patch_accounting"],
        "manifest_sha256": digest(scenario / "manifest.json"), "gold_sha256": digest(scenario / "gold.json"),
        "evaluated_snapshot": final.id,
    }


def mendeley() -> dict:
    """Uphold source accounting without scoring unlabeled template rows."""

    root = Path("data/raw") / SOURCE_ID
    local_review = Path("data/holdout") / SOURCE_ID / "review_template.csv"
    with local_review.open(newline="", encoding="utf-8") as stream:
        review = list(csv.DictReader(stream))
    labelled = [row for row in review if row["field"] and row["expected_action"] and row["evidence"]]
    if labelled:
        raise ValueError("Review labels are present and need independent adjudication provenance")
    products_hash, product_count = _product_reference(root / "Products.csv")
    raw = ingest(root / "Transactions.csv", source_id=SOURCE_ID, declared_table="orders", header_hints=ORDER_HEADER_HINTS)
    if raw.source_file_hash != TRANSACTIONS_SHA256:
        raise ValueError("Real POS source hash differs from the pinned version")
    rows = raw.sheets[0].parsed
    scoped_receipts = Counter((row.values["Outlet"], row.values["ReceiptNumber"]) for row in rows)
    return {
        "review_rows": len(review), "adjudicated_labels": 0, "input_rows": raw.n_input,
        "parsed_rows": raw.n_parsed, "quarantined_rows": raw.n_quarantined,
        "rows_by_outlet": dict(sorted(Counter(row.values["Outlet"] for row in rows).items())),
        "repeated_outlet_receipt_observations": sum(count - 1 for count in scoped_receipts.values()),
        "product_reference_rows": product_count, "transactions_sha256": raw.source_file_hash,
        "products_sha256": products_hash, "repair_precision": None, "repair_recall": None,
        "damage_rate": None, "false_merges": None, "evaluation": "Intake only; no independently adjudicated truth",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/final-repair-evaluation.json"))
    parser.add_argument("--run-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = {"registry_sha256": digest(Path("config/model_registry.yaml")),
              "synthetic": [evaluate(rate, args.run_root / f"synthetic-{rate}") for rate in RATES],
              "mendeley": mendeley()}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
