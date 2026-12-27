"""Worker examples from explicit development partitions and source-backed labels."""

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from typing import Any

from src.contracts import WorkerId
from src.ingest import _ambiguous_date
from src.profile import Profiler, RawRow, Settings, Source, read_sources
from src.workers import WORKERS
from src.workers.base import Case, Record, SourcePolicy, Value, header_id
from src.workers.w2_format import typed_number
from training.features import Partition, _local, _partition, _partition_directory, _read_csv
from training.real_development import CUISINES, LOCATIONS, _restaurant_group

RATE = 10


@dataclass(frozen=True, slots=True)
class WorkerControls:
    """Volume limits for deterministic worker control sampling."""

    train_scalar_controls: int = 600
    validation_scalar_controls: int = 200
    normal_amount_controls_per_group: int = 220
    anomaly_fit_max_rows: int = 1400


@dataclass(frozen=True, slots=True)
class Example:
    """External truth attached after the worker has constructed its choices."""

    case: Case
    group: str
    truth: Value | None
    repair: bool
    genuine: bool = False


@dataclass(slots=True)
class Scenario:
    """Scoped synthetic source views, supplied evidence, and labels."""

    records: dict[str, Record]
    headers: dict[str, Record]
    policies: dict[str, SourcePolicy]
    labels: dict[str, Any]
    manifest: list[dict[str, Any]]
    anomaly_details: dict[str, dict[str, object]]
    group_by_source: dict[str, str]
    file_hashes: dict[str, str]


def _scenario(root: Path, partition: Partition, settings: Settings) -> Scenario:
    _partition(partition)
    directory = _partition_directory(root, "scenarios", f"{RATE:02d}pct", partition)
    data = _partition_directory(directory, "data")
    profiler = Profiler(settings)
    records, headers, policies, group_by_source, file_hashes = {}, {}, {}, {}, {}
    grouped: dict[str, list[Source]] = defaultdict(list)
    for folder in sorted(data.iterdir()):
        if not _local(folder).is_dir():
            continue
        site, number, role = folder.name.split("-", 2)
        if site != "site" or not number.isdecimal():
            raise ValueError("Unknown synthetic group")
        group = f"synthetic:{site}-{number}"
        for path in sorted(folder.glob("*.csv")):
            if path.name not in {"orders.csv", "listings.csv", "outlets.csv", "venues.csv", "brands.csv"}:
                continue
            key = path.relative_to(data).as_posix()
            real, = read_sources(_local(path), source_key=key, benchmark_ids=True)
            if not real.table:
                raise ValueError(f"Unrecognized development source: {key}")
            grouped[group].append(real)
            group_by_source[key] = group
            file_hashes[key] = real.digest
            policies[key] = SourcePolicy(
                currency="INR" if real.table == "orders" else "",
                mappings=(("Total_Sales", "gross_amount"),) if role == "orders" else (),
                authoritative_fields=("status",) if role == "orders" else (),
                outlet_namespace="synthetic-registry",
            )
            for row in real.rows:
                values = {name: value for name, value in row.values.items() if name not in {"row_id", "source_id"}}
                if "Total_Sales" in values:
                    values["gross_amount"] = values["Total_Sales"]
                records[row.id] = Record(row.id, real.table, key, values)
            for header in real.headers:
                if header in {"row_id", "source_id"}:
                    continue
                identifier = header_id(key, header)
                sample = next((row.values[header] for row in real.rows if row.values.get(header)), "")
                headers[identifier] = Record(identifier, real.table, key, {
                    "header": header, "sample": sample, "occupied": "|".join(name for name in real.headers if name != header),
                })
    anomaly_details = {}
    for sources in grouped.values():
        orders = [source for source in sources if source.table == "orders"]
        for item in profiler.build(orders).candidates:
            if item.code == "ANOMALY_AMOUNT_SPIKE":
                anomaly_details[item.row_ids[0]] = item.evidence
    labels, manifest = {}, []
    for name in ("gold.json", "manifest.json"):
        payload = _local(directory / name).read_bytes()
        file_hashes[name] = sha256(payload).hexdigest()
        if name == "gold.json":
            labels = json.loads(payload)
        else:
            manifest = json.loads(payload)
    return Scenario(records, headers, policies, labels, manifest, anomaly_details, group_by_source, file_hashes)


def worker_examples(root: Path, uci: Path, partition: Partition, seed: int, settings: Settings,
                    controls: WorkerControls = WorkerControls(),
                    ) -> tuple[dict[WorkerId, list[Example]], dict[str, str]]:
    """Create common candidate sets for all algorithms on one partition."""

    scenario = _scenario(root, partition, settings)
    output = {worker: [] for worker in WORKERS}
    workers = {identifier: cls(settings) for identifier, cls in WORKERS.items()}
    rng = Random(f"worker-data:{seed}:{partition}")
    records, policies, labels = scenario.records, scenario.policies, scenario.labels

    def add(worker: WorkerId, row: Record, column: str, truth: Value | None, repair: bool, *,
            reference: Record | None = None, policy: SourcePolicy | None = None,
            reference_policy: SourcePolicy | None = None, details: dict[str, object] | None = None,
            group: str | None = None, genuine: bool = False) -> None:
        peers = () if reference is None else ((reference, reference_policy or policies[reference.source]),)
        case = workers[worker].case(row, column, policy or policies[row.source], peers=peers, details=details)
        if case is None:
            case = Case(row, column, row.values.get(column), "abstain", ())
        output[worker].append(Example(case, group or scenario.group_by_source[row.source], truth, repair, genuine))

    for label in labels["schema_mappings"]:
        header, source = label["source_field"], label["file"]
        row = scenario.headers.get(header_id(source, header))
        if row is not None:
            expected = label["canonical_field"]
            add("W1", row, header, expected, expected is not None and expected != header)
    if partition == "train":
        # The natural alias benchmark is sparse. Expand only with approved aliases from training sources.
        templates = [(row, target, alias) for row in scenario.headers.values()
                     for target, aliases in settings.aliases["headers"].get(row.table, {}).items()
                     if row.values["header"] == target for alias in aliases]
        rng.shuffle(templates)
        for row, target, alias in templates:
            changed = Record(row.id, row.table, row.source, {**row.values, "header": alias})
            add("W1", changed, alias, target, True,
                policy=replace(policies[row.source], mappings=((alias, target),)))

    known_spikes = {item["row_ids"][0] for item in labels["legitimate_anomalies"]}
    dirty_fields = set()
    w7_errors = set()
    for entry in scenario.manifest:
        if entry["operation"] != "cell":
            continue
        identifier, column, code = entry["row_id"], entry["field"], entry["issue_code"]
        dirty_fields.add((identifier, column))
        row = records.get(identifier)
        if row is None:
            continue
        if code == "FORMAT_CURRENCY_TEXT":
            add("W2", row, column, typed_number(entry["gold_value"]), True)
        elif code == "FORMAT_AMBIGUOUS_DATE":
            add("W2", row, column, None, False)
        elif code == "MISSING_DELIVERY_MINUTES":
            add("W3", row, column, float(entry["gold_value"]), True)
        elif code == "SEMANTIC_STATUS_TYPO":
            add("W4", row, column, entry["gold_value"], True)
        elif code == "ANOMALY_AMOUNT_SPIKE":
            w7_errors.add(identifier)
            add("W7", row, column, True, True, details=scenario.anomaly_details.get(identifier))
    replay_ids = {item["row_ids"][-1] for item in labels["duplicate_pairs"]
                  if item["reason"] == "repeated_export"}
    originals = [row for row in records.values() if row.table == "orders"
                 and row.id not in replay_ids and policies[row.source].authoritative_fields]
    rng.shuffle(originals)
    local_controls = defaultdict(int)
    for row in originals:
        group = scenario.group_by_source[row.source]
        if row.id in known_spikes:
            add("W7", row, "gross_amount", None, False, details=scenario.anomaly_details.get(row.id), genuine=True)
        elif row.id not in w7_errors and local_controls[group] < controls.normal_amount_controls_per_group:
            add("W7", row, "gross_amount", None, False, details=scenario.anomaly_details.get(row.id))
            local_controls[group] += 1
    scalar_limit = controls.train_scalar_controls if partition == "train" else controls.validation_scalar_controls
    for row in originals[:scalar_limit]:
        for worker, column in (("W2", "gross_amount"), ("W3", "delivery_minutes"), ("W4", "status")):
            value = row.values.get(column, "")
            if (row.id, column) not in dirty_fields and value and not (worker == "W2" and not value[0].isdigit()):
                truth = value if worker == "W4" else None
                add(worker, row, column, truth, False)
        if partition == "train" and row.values.get("status") == "cancelled":
            changed = Record(row.id, row.table, row.source, {**row.values, "status": "canceled"})
            add("W4", changed, "status", "cancelled", True)
        if partition == "train" and row.values.get("placed_at", "").startswith("2026-04-"):
            date = row.values["placed_at"]
            if not _ambiguous_date(f"{date[8:10]}/04/2026"):
                changed = Record(row.id, row.table, row.source, {**row.values, "placed_at": f"{date[8:10]}/04/2026"})
                add("W2", changed, "placed_at", date[:10], True)
    conflict_ids = {tuple(sorted(item["row_ids"])) for item in labels["conflicts"] if item["conflict"]}
    for item in labels["duplicate_pairs"]:
        first, second = (records[identifier] for identifier in item["row_ids"])
        duplicate = item["duplicate"] and tuple(sorted(item["row_ids"])) not in conflict_ids
        add("W5", second, "external_order_id", first.id if duplicate else None, duplicate, reference=first)
    for item in labels["outlet_matches"]:
        first, second = (records[identifier] for identifier in item["row_ids"])
        match = item["same_outlet"]
        add("W6", second, "outlet_name", first.id if match else None, match, reference=first)
    for item in labels["conflicts"]:
        first, second = (records[identifier] for identifier in item["row_ids"])
        expected = item["gold_value"] if item["conflict"] else second.values["status"]
        add("W8", second, "status", expected, item["conflict"], reference=first)
    if partition == "train":
        # Versioned decisions with no approving witness remain explicit abstentions.
        for item in labels["conflicts"]:
            if item["conflict"]:
                first, second = (records[identifier] for identifier in item["row_ids"])
                add("W8", second, "status", None, False, reference=first,
                    policy=SourcePolicy(currency="INR"), reference_policy=SourcePolicy(currency="INR"))

    real = _partition_directory(uci, partition)
    places = {row["row_id"]: row for row in _read_csv(real / LOCATIONS)}
    cuisines = {row["row_id"]: row for row in _read_csv(real / CUISINES)}
    references = json.loads(_local(real / "source_labels.json").read_text(encoding="utf-8"))["place_links"]
    real_policy = SourcePolicy(outlet_namespace="uci-restaurant-232")
    for link in references:
        place, cuisine = places[link["location_row_id"]], cuisines[link["cuisine_row_id"]]
        if place["placeID"] != cuisine["placeID"]:
            raise ValueError("UCI labels do not match the published relationship")
        group = f"uci:{_restaurant_group(place)}"
        first = Record(place["row_id"], "outlets", LOCATIONS, {
            "outlet_id": place["placeID"], "outlet_name": place["name"],
            "address": place["address"], "city": place["city"], "pincode": place["zip"],
        })
        second = Record(cuisine["row_id"], "listings", CUISINES, {
            "outlet_id": cuisine["placeID"], "cuisine": cuisine["Rcuisine"],
        })
        add("W6", second, "outlet_name", first.id, True, reference=first, policy=real_policy,
            reference_policy=real_policy, group=group)
    fingerprints = dict(scenario.file_hashes)
    for path in (real / LOCATIONS, real / CUISINES, real / "source_labels.json"):
        fingerprints[f"uci/{path.name}"] = sha256(_local(path).read_bytes()).hexdigest()
    return output, fingerprints
