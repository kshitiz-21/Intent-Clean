"""Compare the existing optional router on source-backed POS routing cases."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import csv
from decimal import Decimal
from hashlib import file_digest, sha256
import json
from pathlib import Path
from random import Random
import re

from src.contracts import Issue, WorkerId
from src.ingest import ingest
from src.profile import Settings, decimal_value, iso_value
from src.router import RouteTarget, Router, RouterModel

SNAPSHOT = "pos-routing-evaluation"
SEED = 20260421
SAMPLE_PER_FAMILY = 5
SCOPES: dict[str, tuple[WorkerId, ...]] = {
    "schema": ("W1", "W2", "W4"),
    "time": ("W1", "W2", "W3"),
    "money": ("W1", "W2", "W3", "W7", "W8"),
    "label": ("W1", "W2", "W4", "W8"),
    "identity": ("W1", "W5", "W6", "W8"),
}


@dataclass(frozen=True)
class Case:
    """An issue, its expected destination and independently defined worker scope."""

    issue: Issue
    expected: RouteTarget
    scope: tuple[WorkerId, ...]
    cohort: str
    family: str


def _case(identifier: str, family: str, expected: RouteTarget, channel: str, table: str, column: str,
          description: str, cohort: str, *, sample: str = "", code: str = "UNCLASSIFIED") -> Case:
    characters = max(1, len(sample))
    # Use observed lexical features. Exact detector hits and labels are intentionally absent.
    features = ({"length": min(len(sample) / 128, 1.),
                 "digit_fraction": sum(char.isdigit() for char in sample) / characters,
                 "letter_fraction": sum(char.isalpha() for char in sample) / characters,
                 "punctuation_fraction": sum(not char.isalnum() and not char.isspace() for char in sample) / characters,
                 "numeric": float(decimal_value(sample) is not None),
                 "temporal": float(iso_value(sample) is not None)} if sample else {})
    issue = Issue(id=identifier, snapshot=SNAPSHOT, code=code, table=table, column=column, row_ids=[], score=.65,
                  evidence={"description": description, "feature_summary": features})
    return Case(issue, expected, SCOPES.get(channel, ()), cohort, family)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _source_backed(root: Path, fixture: Path) -> list[Case]:
    """Derive unclassified scenarios from observed values and raw-to-clean differences."""

    raw = _rows(root / "pos_export_raw.csv")
    clean = {(row["order_id"], row["line_no"]): row for row in _rows(root / "order_items_clean.csv")}
    copies = Counter(tuple(row.values()) for row in raw)
    pools = defaultdict(dict)
    for row in raw:
        key = row["Order ID"], row["Line No"]
        if key not in clean:
            continue
        price = row["Unit Price"].strip()
        clean_price = Decimal(clean[key]["unit_price"])
        parsed_price = Decimal(price.removeprefix("$"))
        day = row["Order Date"]
        slash_date = re.fullmatch(r"(0[1-9]|1[0-2])/(0[1-9]|1[0-2])/\d{4}", day)
        matches = {
            "slash_date": slash_date is not None and slash_date[1] != slash_date[2],
            "currency_text": price.startswith("$") and parsed_price == clean_price,
            "price_scale": parsed_price == 10 * clean_price,
            "line_replay": copies[tuple(row.values())] > 1,
            "menu_alias": row["Item Name"] != clean[key]["item"],
        }
        for family, matches_observation in matches.items():
            if matches_observation:
                pools[family].setdefault(key[0], row)
    scenarios = {
        "slash_date": ("W2", "time", "order_items", "placed_at", "Order Date", (
            "The date is {value}. Both calendar readings are valid and the export has no convention in its header.",
            "The trading-day field contains {value}; the other system cannot tell which part is the month.",
            "One sale was posted with {value}, but we cannot tell which business day it belongs to."),
        ),
        "currency_text": ("W2", "money", "order_items", "unit_price", "Unit Price", (
            "The spreadsheet shows {value} on a line but refuses to treat the cell as a number.",
            "The checkout shows {value}; the cents look intact but the import treats the amount as a string.",
            "The sale line still reads {value}, and sorting the column puts it with the words."),
        ),
        "price_scale": ("REVIEW", "money", "order_items", "unit_price", "Unit Price", (
            "The line charged {value}, much more than the catalog suggests. A discount or an override has not been ruled out.",
            "The payment line at {value} seems too high for this item. We have no authorization to change the charged price.",
            "The receipt records {value}. The catalog difference could be a promotion, an override, or a keying mistake."),
        ),
        "line_replay": ("REVIEW", "identity", "order_items", "line_id", "Line No", (
            "A second copy repeats the same receipt line number and the same line values. The other lines on the order must stay.",
            "There are two identical copies of a single menu line within a slip; other items in the receipt differ.",
            "The export repeats one numbered line verbatim. Deleting or merging the entire receipt would lose other lines."),
        ),
        "menu_alias": ("REVIEW", "label", "order_items", "item_name", "Item Name", (
            "The item shows as {value}, and the store's approved catalog or spelling crosswalk is unavailable.",
            "Only {value} appears at checkout. The menu copy needed to confirm the intended item was not included.",
            "The dish is written as {value}; there is no approved name mapping for this feed."),
        ),
    }
    generator = Random(SEED)
    used_orders = set()
    cases = []
    for family, (answer, scope, table, column, field, descriptions) in scenarios.items():
        candidates = sorted(pools[family].keys() - used_orders)
        if len(candidates) < SAMPLE_PER_FAMILY:
            raise ValueError(f"Insufficient observed cases for {family}")
        for number, order in enumerate(generator.sample(candidates, SAMPLE_PER_FAMILY), 1):
            used_orders.add(order)
            value = pools[family][order][field]
            text = descriptions[(number - 1) % len(descriptions)].format(value=value)
            cases.append(_case(f"harbor-{family}-{number}", family, answer, scope, table, column, text,
                               "source_backed", sample=value))
    sheet, = ingest(root / "pos_export_raw.csv").sheets
    if sheet.grain_problem != "ambiguous_grain" or set(sheet.candidates) != {"orders", "order_items"}:
        raise ValueError("The Harbor feed no longer reproduces the mixed-grain observation")
    cases.append(_case("harbor-grain", "mixed_grain", "W1", "schema", "unknown", "__grain__",
                       "Each number on the docket has several menu entries with the same sale subtotal. Which headers "
                       "belong to the sale and which belong to its individual lines?", "source_backed"))
    fixture_rows = _rows(fixture)
    values = {
        "fixture-date": (next(row["OrderDate"] for row in fixture_rows if row["OrderDate"] == "03/04/2026"),
                         "W2", "time", "placed_at", "The slip gives {value}. This could describe two different trading days."),
        "fixture-status": (next(row["Status"] for row in fixture_rows if row["Status"] == "delivrd"),
                           "W4", "label", "status", "The printed fulfilment state is {value}; the local glossary has an approved spelling."),
        "fixture-money": (next(row["Total_Sales"] for row in fixture_rows if row["Total_Sales"] == "INR 600"),
                          "W2", "money", "gross_amount", "The amount appears as {value} and cannot be added by the sheet."),
    }
    for key, (value, expected, scope, field, text) in values.items():
        cases.append(_case(key, key.removeprefix("fixture-"), expected, scope, "orders", field,
                           text.format(value=value), "source_backed", sample=value))
    return cases


# New challenges cover POS situations absent from the supplied single-restaurant export.
CHALLENGES = (
    ("W1", "schema", "orders", "headers", "Terminal A calls its receipt number BillRef; the receiving table expects the identifier elsewhere."),
    ("W1", "schema", "settlements", "headers", "A reconciliation file includes credited amounts in a column labelled Proceeds; confirm the correct schema slot before loading."),
    ("W2", "time", "orders", "placed_at", "The imported timestamp reads 07/09/2025 17:20; the terminal region is unset."),
    ("W2", "money", "settlements", "payout", "The processor writes EUR 1.200,50 in the payout cell and documented European separators."),
    ("W3", "time", "orders", "delivery_minutes", "The completed dispatch has no elapsed minutes. Channel and order time are present; any value would be an estimate."),
    ("W3", "time", "orders", "delivery_minutes", "The courier completed the trip. We only have when it was placed and the fulfilment channel, with no duration recorded."),
    ("W4", "label", "orders", "status", "The fulfilment feed says canceled, and both systems agree on the cancellation. The glossary uses cancelled."),
    ("W4", "label", "orders", "status", "The terminal printed delivrd. Only the approved wording needs to change; the delivery event is agreed."),
    ("W5", "identity", "orders", "external_order_id", "Two whole sale records have the same merchant receipt number, outlet, time, status and amount after an overlapping ZIP export."),
    ("W5", "identity", "orders", "external_order_id", "The exact same completed sale appears in two extracts with matching namespace, receipt number and transaction time."),
    ("W6", "identity", "outlets", "outlet_id", "The registry confirms the same outlet ID and site, but the two listings abbreviate the shop name differently."),
    ("W6", "identity", "outlets", "outlet_id", "Two listings share a verified registry key, venue and brand. Their front-counter outlet names are written differently."),
    ("W7", "money", "orders", "gross_amount", "A private-event receipt is unusually large for its channel. The itemized sale and the amount agree."),
    ("W7", "money", "orders", "gross_amount", "This branch charged ten times its usual check during a group booking. The supporting bill balances, so flag it for observation."),
    ("W8", "label", "orders", "status", "The online store and the till report delivered and refunded for the same receipt, at the same recorded instant."),
    ("W8", "label", "orders", "status", "Two independent feeds disagree about the terminal fulfilment state of a verified matching sale."),
    ("REVIEW", "money", "orders", "gross_amount", "Gross dropped after a partial refund, but there is no refund ledger or definition of how this field is calculated."),
    ("REVIEW", "time", "orders", "delivery_minutes", "This cancelled order shows no minutes. We cannot tell whether the source recorded a courier handoff."),
    ("REVIEW", "identity", "orders", "external_order_id", "The same short number appears on two stores' slips. Store namespaces and transaction timestamps are unavailable."),
    ("REVIEW", "identity", "outlets", "outlet_id", "Two branches use the same brand and abbreviated address, with different registry numbers and no trustworthy crosswalk."),
    ("REVIEW", "label", "orders", "status", "The vendor reports staged-limbo, a previously undocumented status with no canonical definition."),
    ("REVIEW", "schema", "unknown", "__grain__", "The export has no keys or schema evidence and may combine a sale, a payout and a stock movement."),
    ("REVIEW", "unscoped", "unknown", "", "An unexplained problem was reported on an unidentified export with no field or evidence."),
)


def evaluate(model: RouterModel, cases: list[Case], settings: Settings) -> dict:
    """Measure wrong-worker dispatches and reviews over equal case populations."""

    scopes = {case.issue.id: case.scope for case in cases if case.cohort != "known_controls"}
    observations = {case.issue.id: {"id": case.issue.id, "cohort": case.cohort, "family": case.family,
                                   "expected": case.expected, "scope": list(case.scope)} for case in cases}
    results = {}
    for name, router in (("rules_only", Router(settings)), ("constrained_logistic", Router(settings, model))):
        _, routes = router.route([case.issue for case in cases], SNAPSHOT, admissible=scopes)
        summaries = {}
        for route in routes:
            item = asdict(route)
            del item["issue_id"]
            observations[route.issue_id][name] = item
        for cohort in ("ambiguous_total", "source_backed", "challenge", "known_controls"):
            subset = [row for row in observations.values() if
                      (row["cohort"] != "known_controls" if cohort == "ambiguous_total" else row["cohort"] == cohort)]
            reviews = sum(row[name]["destination"] == "REVIEW" for row in subset)
            wrong = sum(row[name]["destination"] not in (row["expected"], "REVIEW") for row in subset)
            correct = len(subset) - reviews - wrong
            needed_reviews = sum(row["expected"] == "REVIEW" for row in subset)
            unnecessary = sum(row["expected"] != "REVIEW" and row[name]["destination"] == "REVIEW" for row in subset)
            unsafe = sum(row["expected"] == "REVIEW" and row[name]["destination"] != "REVIEW" for row in subset)
            summaries[cohort] = {
                "support": len(subset), "reviews": reviews, "review_rate": reviews / len(subset),
                "wrong_worker_assignments": wrong, "wrong_worker_rate": wrong / len(subset),
                "correct_worker_assignments": correct, "expected_reviews": needed_reviews,
                "unnecessary_reviews": unnecessary, "required_reviews_missed": unsafe,
                "assignment_precision": correct / (len(subset) - reviews) if reviews < len(subset) else None,
            }
        results[name] = summaries
    baseline, learned = (results[name]["ambiguous_total"] for name in ("rules_only", "constrained_logistic"))
    parity = all(row["rules_only"]["destination"] == row["constrained_logistic"]["destination"] == row["expected"]
                 for row in observations.values() if row["cohort"] == "known_controls")
    safe = (learned["wrong_worker_assignments"] <= baseline["wrong_worker_assignments"]
            and learned["reviews"] < baseline["reviews"] and parity)
    return {"metrics": results, "known_code_parity": parity, "enablement_gate_passed": safe,
            "outcomes": list(observations.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/phase4/router-model.json"))
    parser.add_argument("--pos", type=Path, default=Path("restaurant-sales-analytics-main"))
    parser.add_argument("--fixture", type=Path, default=Path("tests/fixtures/pos_mg_road.csv"))
    parser.add_argument("--report", type=Path, default=Path("experiments/phase4-router-pos.json"))
    args = parser.parse_args()
    settings = Settings.load()
    model = RouterModel.load(args.model, settings)
    cases = _source_backed(args.pos, args.fixture)
    cases.extend(_case(f"challenge-{number}", field, expected, scope, table, field, description, "challenge")
                 for number, (expected, scope, table, field, description) in enumerate(CHALLENGES, 1))
    files = (args.model, args.pos / "pos_export_raw.csv", args.pos / "order_items_clean.csv", args.fixture)
    known = [_case(f"known-{code}", code, worker, "", "orders", "", "", "known_controls", code=code)
             for code, worker in sorted(settings.rules["issue_codes"].items())]
    report = evaluate(model, cases + known, settings)
    report.update({"seed": SEED, "model_threshold": model.threshold, "input_sha256": {path.name: _sha(path) for path in files},
                   "cases_sha256": sha256(json.dumps([{**asdict(case), "issue": case.issue.model_dump(mode="json")}
                                                      for case in cases + known], sort_keys=True).encode()).hexdigest(),
                   "protocol_sha256": _sha(Path(__file__)),
                   "enablement_rule": "Strictly fewer manual reviews, no additional wrong-worker assignments, and exact-code parity.",
                   "scope": "Offline routing only. Source-derived unclassified descriptions and separate hand-authored cases."})
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Known-code parity: {report['known_code_parity']}; enablement gate: {report['enablement_gate_passed']}")


if __name__ == "__main__":
    main()
