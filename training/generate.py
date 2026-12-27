"""Generate clean restaurant records and build the offline benchmark."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

DEFAULT_SEED = 20260403
CHANNELS = ("pos", "swiggy", "zomato")
START = datetime(2026, 4, 1, 12, tzinfo=UTC)
Row = dict[str, str]
FileKey = tuple[str, str]


@dataclass(slots=True)
class Group:
    """Clean source files and entity labels for one indivisible group."""

    id: str
    files: dict[FileKey, list[Row]] = field(default_factory=dict)
    labels: dict[str, list[dict[str, object]]] = field(default_factory=dict)

    def add(self, source_name: str, table: str, **values: str) -> Row:
        """Add a source record with a reproducible synthetic row ID."""

        source_id = f"{self.id}-{source_name}"
        rows = self.files.setdefault((source_id, table), [])
        row_id = sha256(f"{source_id}/{table}/{len(rows) + 1}".encode()).hexdigest()[:32]
        row = {"row_id": row_id, "source_id": source_id, **values}
        rows.append(row)
        return row

    def label(self, kind: str, *rows: Row, **values: object) -> None:
        """Record external gold truth for related source records."""

        self.labels.setdefault(kind, []).append(
            {"row_ids": [row["row_id"] for row in rows], **values}
        )


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def _generate_orders(group: Group, outlet: Row, rng: Random, order_count: int) -> None:
    outlet_id = outlet["outlet_id"]
    examples: list[Row] = []
    for index in range(order_count):
        channel = CHANNELS[max(0, index - 1) % len(CHANNELS)]
        order_id = f"{index + 1:06d}"
        namespace = f"{channel}:{outlet_id}"
        order_key = f"{namespace}:{order_id}"
        timestamp = START + timedelta(minutes=max(0, index - 1) * 43)
        spike = index == 2
        items = [("Biryani", "main", 1, 45_000)] if index < 2 else [
            (name, category, 24 if spike else rng.randint(1, 4), rng.randrange(120, 550) * 100)
            for name, category in rng.sample(
                [("Biryani", "main"), ("Dosa", "main"), ("Lassi", "drink"), ("Halwa", "dessert")],
                3 if spike else rng.randint(1, 3),
            )
        ]
        gross = sum(qty * price for _, _, qty, price in items)
        status = {0: "cancelled", 1: "refunded", 2: "partially_refunded"}.get(
            (index - 30) % 37 if index >= 30 else -1, "delivered"
        )
        discount = 0 if index < 3 or status == "cancelled" else gross // 20
        tax = 0 if status == "cancelled" else (gross - discount) // 20
        charged = gross - discount + tax
        refund = charged if status == "refunded" else charged // 4 if status == "partially_refunded" else 0
        net = 0 if status == "cancelled" else charged - refund
        values = {
            "order_key": order_key,
            "order_namespace": namespace,
            "outlet_id": outlet_id,
            "channel": channel,
            "external_order_id": order_id,
            "placed_at": timestamp.isoformat(),
            "status": status,
            "currency": "INR",
            "gross_amount": _money(gross),
            "discounts": _money(discount),
            "tax": _money(tax),
            "refund_amount": _money(refund),
            "net_sales": _money(net),
            "delivery_minutes": "" if status == "cancelled" else str(35 if index < 2 else rng.randint(20, 65)),
        }
        order = group.add("orders", "orders", **values)
        if index < 2:
            examples.append(order)
        if spike:
            group.label("legitimate_anomalies", order, field="gross_amount", value=values["gross_amount"],
                        reason="festival_bulk_order", action="retain")
        for line, (name, category, qty, price) in enumerate(items, start=1):
            group.add(
                "orders", "order_items", order_key=order_key, line_id=f"{line:02d}", item_name=name, category=category,
                quantity=str(qty), unit_price=_money(price), line_total=_money(qty * price),
            )
        if channel != "pos" and status != "cancelled":
            commission = net // 10
            fee = min(500, net - commission)
            group.add(
                "payments", "settlements", channel=channel, settlement_id=f"S-{order_key}", order_key=order_key,
                commission=_money(commission), fee=_money(fee), payout=_money(net - commission - fee),
                settlement_date=(timestamp + timedelta(days=2)).date().isoformat(),
            )
        if index % 10 == 0:
            observation = group.add("order-export", "orders", **values)
            group.label("duplicate_pairs", order, observation, duplicate=True, reason="overlapping_export")
            group.label("conflicts", order, observation, field="status", conflict=False, gold_value=status)
    group.label("duplicate_pairs", *examples, duplicate=False, reason="similar_distinct_orders")


def generate(seed: int = DEFAULT_SEED, *, site_groups: int = 10, orders_per_outlet: int = 500,
             site_offset: int = 0) -> list[Group]:
    """Build grouped orders, exports, and 50 listings per outlet."""

    if site_groups < 5 or site_groups % 5 or orders_per_outlet < 100 or site_offset < 0:
        raise ValueError("Use a positive multiple of five site groups and at least 100 orders per outlet")
    rng = Random(seed)
    groups = []
    for index in range(site_offset, site_offset + site_groups):
        group = Group(f"site-{index + 1:02d}")
        groups.append(group)
        brands: list[Row] = []
        venues: list[Row] = []
        outlets: list[Row] = []
        same_brand = index % 2 == 0
        for branch in range(2):
            sequence = 2 * index + branch + 1
            if branch == 0 or not same_brand:
                brands.append(group.add("registry", "brands", brand_id=f"B{sequence:03d}",
                                        brand_name=f"{rng.choice(['Coriander', 'Pepper', 'Saffron'])} Kitchen {sequence}"))
            if branch == 0 or same_brand:
                venues.append(group.add("registry", "venues", venue_id=f"V{sequence:03d}",
                                        address=f"{sequence} Market Road", locality="Central", city="Bengaluru",
                                        pincode=f"{560000 + sequence:06d}"))
            outlet = group.add(
                "registry", "outlets", outlet_id=f"O{sequence:03d}", brand_id=brands[-1]["brand_id"],
                venue_id=venues[-1]["venue_id"], outlet_name=f"{brands[-1]['brand_name']} at {venues[-1]['address']}",
            )
            outlets.append(outlet)
            _generate_orders(group, outlet, rng, orders_per_outlet)
            for snapshot in range(50):
                platform = ("directory", "marketplace")[snapshot % 2]
                listing = group.add(
                    platform, "listings", outlet_id=outlet["outlet_id"], source=platform,
                    observed_at=(START + timedelta(days=snapshot)).date().isoformat(),
                    rating=f"{rng.uniform(3, 5):.1f}", rating_scale="5", rating_count=str(rng.randint(10, 900)),
                    cuisine="South Indian", price_basis="for_two", price=str(rng.randrange(400, 1600, 50)),
                    online_order_available="yes", outlet_name=outlet["outlet_name"],
                )
                group.label("outlet_matches", outlet, listing, same_outlet=True)
        group.label("outlet_matches", *outlets, same_outlet=False,
                    reason="same_brand_distinct_venues" if same_brand else "distinct_brands_shared_venue")
    return groups


def write_csv(path: Path, rows: list[Row], fields: tuple[str, ...]) -> None:
    """Write a deterministic UTF-8 CSV with preserved string values."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, content: object) -> None:
    """Write metadata outside the feature CSVs."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _write_benchmark(
    output: Path, splits: dict[str, list[Group]], seed: int, split_seed: int, corruption_seed: int,
    rates: tuple[int, ...] | None,
) -> dict[str, dict[str, int]]:
    from training.corrupt import RATES, write_scenario

    selected_rates = RATES if rates is None else rates
    if not selected_rates or len(set(selected_rates)) != len(selected_rates) or not set(selected_rates) <= set(RATES):
        raise ValueError("Select distinct corruption rates from 5, 10, and 20")
    counts: dict[str, dict[str, int]] = {}
    for name, members in splits.items():
        tables: Counter[str] = Counter()
        for group in members:
            for (source, table), rows in group.files.items():
                write_csv(output / "clean" / name / source / f"{table}.csv", rows, tuple(rows[0]))
                count_as = "order_export_rows" if source.endswith("-order-export") else table
                tables[count_as] += len(rows)
        counts[name] = dict(tables)
    seeds = Random(corruption_seed).sample(range(2**32), len(splits) * len(selected_rates))
    scenarios = []
    for (name, members), offset in zip(splits.items(), range(0, len(seeds), len(selected_rates)), strict=True):
        for rate, scenario_seed in zip(selected_rates, seeds[offset:offset + len(selected_rates)], strict=True):
            scenario = output / "scenarios" / f"{rate:02d}pct" / name
            scenarios.append({"split": name, **write_scenario(scenario, members, rate, scenario_seed)})
    write_json(output / "summary.json", {
        "data_seed": seed, "split_seed": split_seed, "corruption_seed": corruption_seed,
        "groups": {name: [group.id for group in members] for name, members in splits.items()},
        "clean_rows": counts, "scenarios": scenarios,
    })
    return counts


def build(
    output: Path, *, seed: int, split_seed: int, corruption_seed: int,
    site_groups: int = 10, orders_per_outlet: int = 500, rates: tuple[int, ...] | None = None,
    site_offset: int = 0,
    development_only: bool = False,
) -> dict[str, dict[str, int]]:
    """Split clean data and publish a complete benchmark in a new directory."""

    from training.split import split_groups

    if output.exists():
        raise FileExistsError(output)
    groups = generate(seed, site_groups=site_groups, orders_per_outlet=orders_per_outlet, site_offset=site_offset)
    splits = split_groups(groups, split_seed)
    if development_only:
        del splits["test"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        counts = _write_benchmark(staged, splits, seed, split_seed, corruption_seed, rates)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return counts


def main() -> None:
    """Command-line entry point for offline synthetic data generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SEED + 1)
    parser.add_argument("--corruption-seed", type=int, default=DEFAULT_SEED + 2)
    parser.add_argument("--site-groups", type=int, default=10)
    parser.add_argument("--orders-per-outlet", type=int, default=500)
    parser.add_argument("--site-offset", type=int, default=0)
    parser.add_argument("--rates", type=int, nargs="+", choices=(5, 10, 20))
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    for name, counts in build(args.output, seed=args.seed, split_seed=args.split_seed,
                              corruption_seed=args.corruption_seed, site_groups=args.site_groups,
                              orders_per_outlet=args.orders_per_outlet, site_offset=args.site_offset,
                              rates=tuple(args.rates) if args.rates else None,
                              development_only=args.development_only).items():
        print(f"{name}: {counts} (total {sum(counts.values())})")


if __name__ == "__main__":
    main()
