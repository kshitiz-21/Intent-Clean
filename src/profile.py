"""Read-only profiling, alignments, and rule candidates for Phase 2."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import combinations
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein
import yaml

from src.ingest import CONFIG, DATE_PATTERN, _ambiguous_date, _header_key, ingest, match_headers

NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", re.ASCII)
CURRENCY = re.compile(
    r"(?i)(?:^(?:[A-Z]{3}\s+|[₹$€£¥]\s*)\s*[+-]?\d|\d\s*(?:[₹$€£¥]|\s[A-Z]{3})$)"
)
DATE_FIELDS = frozenset({"placed_at", "observed_at", "settlement_date"})
AMOUNTS = frozenset({"gross_amount", "discounts", "tax", "refund_amount", "net_sales", "unit_price",
                     "line_total", "commission", "fee", "payout", "price"})
PROVENANCE = frozenset({"rowid", "sourceid", "sourcerow", "sourcefilehash"})
TABLES = ("orders", "order_items", "settlements", "outlets", "listings", "venues", "brands", "audit")
FEATURES = (
    "rule_hit", "length", "digit_fraction", "letter_fraction", "space_fraction",
    "punctuation_fraction", "numeric", "temporal", "relative_frequency", "column_missing",
    "column_parse", "column_unique", "has_currency_metadata", "spreadsheet",
    "signal_1", "signal_2", "signal_3", "signal_4",
    *(f"table_{table}" for table in TABLES),
)

Key = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RawRow:
    """Source values plus an opaque event coordinate."""

    id: str
    values: Mapping[str, str]
    formulas: tuple[str, ...] = ()
    source_row: int | None = None


@dataclass(frozen=True, slots=True)
class Source:
    """One source sheet or a trusted, externally described snapshot."""

    key: str
    table: str | None
    headers: tuple[str, ...]
    rows: tuple[RawRow, ...]
    digest: str = ""
    spreadsheet: bool = False
    problem: str | None = None
    grain_candidates: tuple[str, ...] = ()
    header_hints: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Settings:
    """Loaded schema, rules, and independent alias reference."""

    schema: dict[str, Any]
    aliases: dict[str, Any]
    rules: dict[str, Any]
    nulls: dict[str, str]

    @classmethod
    def load(cls, directory: Path = CONFIG) -> "Settings":
        """Read local configuration."""

        schema, aliases, rules = (
            yaml.safe_load((directory / f"{name}.yaml").read_text(encoding="utf-8"))
            for name in ("schema", "aliases", "rules")
        )
        nulls = {token.casefold(): kind for kind, tokens in rules["null_tokens"].items() for token in tokens}
        if not set(rules["checks"].values()).issubset(rules["issue_codes"]):
            raise ValueError("Every configured rule must map to an issue code")
        return cls(schema, aliases, rules, nulls)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One scored coordinate with a fixed, identifier-free feature vector."""

    key: Key
    code: str
    table: str
    column: str
    source: str
    row_ids: tuple[str, ...]
    rule_ids: tuple[str, ...]
    features: tuple[float, ...]
    evidence: dict[str, object]


@dataclass(slots=True)
class Profile:
    """Per-source statistics, batch context, and reusable detection sites."""

    columns: dict[str, dict[str, dict[str, object]]] = field(default_factory=dict)
    alignments: dict[str, dict[str, str]] = field(default_factory=dict)
    duplicate_blocks: list[dict[str, object]] = field(default_factory=list)
    conflicts: list[dict[str, object]] = field(default_factory=list)
    foreign_key_violations: list[dict[str, object]] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    amount_groups: list[dict[str, object]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AlignedRow:
    """A raw record viewed through table-specific column coordinates."""

    source: Source
    raw: RawRow
    values: dict[str, str]


def read_sources(path: Path, *, source_key: str | None = None, benchmark_ids: bool = False,
                 settlement_grain: str | None = None) -> list[Source]:
    """Stage local data, using embedded IDs only for trusted benchmark coordinates."""

    source_key = source_key or str(path.resolve())
    result = ingest(path, source_id=source_key, settlement_grain=settlement_grain)
    sources = []
    for sheet in result.sheets:
        records = sheet.parsed if sheet.table and not sheet.grain_problem else tuple(
            item.row for item in sheet.quarantined if item.row.values
        )
        key = source_key if path.suffix.casefold() == ".csv" else f"{source_key}#{sheet.name}"
        rows = tuple(RawRow(row.values.get("row_id", row.row_id) if benchmark_ids else row.row_id,
                            row.values, row.formulas, row.source_row) for row in records)
        sources.append(Source(key, sheet.table if not sheet.grain_problem else None, sheet.headers, rows,
                              result.source_file_hash, path.suffix.casefold() == ".xlsx",
                              sheet.grain_problem, sheet.candidates))
    return sources


def decimal_value(value: str) -> float | None:
    """Parse a plain decimal without guessing separators or currency."""

    text = value.strip()
    if NUMBER.fullmatch(text):
        number = float(text)
        if math.isfinite(number):
            return number
    return None


def iso_value(value: str) -> date | datetime | None:
    """Read an explicit ISO date or timestamp."""

    text = value.strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])", text):
        return None
    try:
        return date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text)
    except ValueError:
        return None


def _parseable_date(value: str) -> bool:
    if iso_value(value) is not None:
        return True
    match = DATE_PATTERN.fullmatch(value.strip())
    if match is None or _ambiguous_date(value):
        return False
    left, right, year = map(int, match.groups())
    try:
        date(year, min(left, right), max(left, right))
    except ValueError:
        return False
    return True


def _null(value: str, column: str, settings: Settings) -> str | None:
    kind = settings.nulls.get(value.strip().casefold())
    return None if kind == "not_yet_rated" and column != "rating" else kind


def _shape(text: str) -> str:
    return re.sub(r"(.)\1+", r"\1", "".join(
        "D" if char.isdigit() else "A" if char.isalpha() else " " if char.isspace() else char
        for char in text[:160]
    ))


def _column_stats(values: list[str], column: str, expected: str | None,
                  settings: Settings) -> dict[str, object]:
    nulls = Counter(kind for value in values if (kind := _null(value, column, settings)))
    observed = [value for value in values if _null(value, column, settings) is None]
    numbers = [] if expected == "identifier" else [
        number for value in observed if (number := decimal_value(value)) is not None
    ]
    dates = sum(_parseable_date(value) for value in observed)
    if expected is None:
        expected = ("decimal" if observed and len(numbers) == len(observed) else
                    "iso_temporal" if observed and dates == len(observed) else "text")
    successful = len(numbers) if expected == "decimal" else dates if expected == "iso_temporal" else len(observed)
    applicable = len(values) - nulls["not_applicable"]
    quantiles = None
    if numbers:
        q1, median, q3 = (float(x) for x in np.quantile(numbers, [0.25, 0.5, 0.75]))
        quantiles = {"min": min(numbers), "q1": q1, "median": median, "q3": q3, "max": max(numbers)}
    return {
        "type": expected, "observed": len(observed), "applicable": applicable, "null_tokens": dict(nulls),
        "null_token_counts": dict(Counter(value for value in values if _null(value, column, settings))),
        "missing_rate": (applicable - len(observed)) / applicable if applicable else None,
        "parse_rate": successful / len(observed) if observed else None,
        "uniqueness": len(set(observed)) / len(observed) if observed else None,
        "patterns": dict(Counter(_shape(value) for value in observed).most_common(20)),
        "range": quantiles,
    }


class Profiler:
    """Compute upload-local statistics and rules without any learned state."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()
        status = self.settings.aliases["values"]["orders"]["status"]
        self.statuses = {alias.casefold(): target for target, aliases in status.items() for alias in aliases}
        self.canonical_statuses = tuple(status)

    def build(self, sources: Sequence[Source]) -> Profile:
        """Align columns and compute features independently for this batch."""

        result = Profile()
        tables: dict[str, list[AlignedRow]] = defaultdict(list)
        counts: dict[str, dict[str, Counter[str]]] = {}
        for source in sources:
            table = source.table or "unknown"
            definition = self.settings.schema["tables"].get(table, {})
            alignment = match_headers(
                source.headers, definition.get("fields", []),
                self.settings.aliases["headers"].get(table, {}), source.header_hints,
            )
            if table == "listings" and "outlet_name" in source.headers:
                alignment["outlet_name"] = "outlet_name"
            if len(set(alignment.values())) != len(alignment):
                self._emit(result, source, "UNRESOLVED_GRAIN", "__grain__", (), True,
                           {"reason": "ambiguous_header_mapping"}, key=("source", source.key))
                continue
            result.alignments[source.key] = alignment
            result.columns[source.key] = {}
            counts[source.key] = {}
            inverse = {target: header for header, target in alignment.items()}
            shadows = self.settings.schema["shadow_types"].get(table, {})
            for header in source.headers:
                if _header_key(header) in PROVENANCE or not header:
                    continue
                name = alignment.get(header, header)
                status_header = inverse.get("status", "")
                values = [
                    row.values.get(header, "") for row in source.rows
                    if header not in row.formulas and (
                        name != "delivery_minutes"
                        or self.statuses.get(row.values.get(status_header, "").strip().casefold()) != "cancelled"
                    )
                ]
                expected = shadows.get(name) or ("identifier" if name.endswith("_id") or name.endswith("_key") else None)
                result.columns[source.key][header] = _column_stats(values, name, expected, self.settings)
                if header in alignment:
                    counts[source.key][name] = Counter(values)
                    is_alias = _header_key(header) != _header_key(name) and header not in source.header_hints
                    self._emit(result, source, "HEADER_ALIAS", name, (), is_alias,
                               {"raw_header": header, "canonical_candidate": name, "review_required": True},
                               key=("header", source.key, name), text=header, header=header,
                               signals=(Levenshtein.normalized_similarity(_header_key(header), _header_key(name)),))
            if not source.table:
                self._emit(result, source, "UNRESOLVED_GRAIN", "__grain__", (), True,
                           {"reason": source.problem or "unrecognized_grain", "candidates": source.grain_candidates},
                           key=("source", source.key))
                continue
            tables[table]
            for row in source.rows:
                aligned = {name: row.values.get(header, "") for name, header in inverse.items()
                           if header not in row.formulas}
                record = AlignedRow(source, row, aligned)
                tables[table].append(record)
                self._cell_checks(result, record, inverse, counts[source.key], shadows)
        self._relationships(result, tables)
        self._outliers(result, tables.get("orders", []))
        return result

    def _emit(self, result: Profile, source: Source, check: str, column: str, rows: tuple[str, ...],
              hit: bool, evidence: dict[str, object], *, key: Key | None = None, text: str = "",
              header: str | None = None, frequency: float = 0.0, currency: bool = False,
              signals: tuple[float, ...] = ()) -> None:
        code = self.settings.rules["checks"].get(check)
        if code is None:
            return
        text = text[:256]
        denom = max(1, len(text))
        stats = result.columns.get(source.key, {}).get(header or column, {})
        vector = (
            float(hit), len(text) / 256, sum(c.isdigit() for c in text) / denom,
            sum(c.isalpha() for c in text) / denom, sum(c.isspace() for c in text) / denom,
            sum(not (c.isalnum() or c.isspace()) for c in text) / denom,
            float(decimal_value(text) is not None), float(iso_value(text) is not None), frequency,
            float(stats.get("missing_rate") or 0.0), float(stats.get("parse_rate") or 0.0),
            float(stats.get("uniqueness") or 0.0), float(currency), float(source.spreadsheet),
            *signals, *(0.0 for _ in range(4 - len(signals))),
            *(float(source.table == table) for table in TABLES),
        )
        result.candidates.append(Candidate(
            key or ("cell", rows[0], column), code, source.table or "unknown", column, source.key,
            rows, (check,) if hit else (), vector, evidence,
        ))

    def _cell_checks(self, result: Profile, row: AlignedRow, headers: Mapping[str, str],
                     counts: Mapping[str, Counter[str]], shadows: Mapping[str, str]) -> None:
        values = row.values
        status = values.get("status", "").strip().casefold()
        canonical_status = self.statuses.get(status)

        def emit(check: str, column: str, hit: bool, evidence: dict[str, object],
                 signals: tuple[float, ...] = ()) -> None:
            value = values[column]
            self._emit(result, row.source, check, column, (row.raw.id,), hit, evidence,
                       text=value, header=headers[column], frequency=counts[column][value] / max(1, counts[column].total()),
                       currency=bool(values.get("currency")), signals=signals)

        for name, value in values.items():
            null = _null(value, name, self.settings)
            if name == "delivery_minutes" and canonical_status and canonical_status != "cancelled":
                if null != "not_applicable":
                    emit("DELIVERY_MISSING", name, null == "unknown", {"null_kind": null, "applicable": True},
                         (float(null == "unknown"),))
            if null:
                continue
            if name == "status":
                similarity = max(Levenshtein.normalized_similarity(status, item) for item in self.canonical_statuses)
                emit("STATUS_DICTIONARY", name, status not in self.canonical_statuses,
                     {"raw_value": value[:128], "approved_candidate": canonical_status}, (similarity,))
            if name in DATE_FIELDS:
                ambiguous = _ambiguous_date(value)
                emit("AMBIGUOUS_DATE", name, ambiguous, {"raw_value": value[:128], "conversion": "abstain"})
                if not ambiguous and not _parseable_date(value):
                    emit("INVALID_DATE", name, True, {"raw_value": value[:128], "conversion": "abstain"})
            if shadows.get(name) == "decimal":
                has_currency_text = name in AMOUNTS and bool(CURRENCY.search(value.strip()))
                if name in AMOUNTS:
                    emit("CURRENCY_TEXT", name, has_currency_text, {"raw_value": value[:128]})
                if not has_currency_text and decimal_value(value) is None:
                    emit("INVALID_NUMBER", name, True, {"raw_value": value[:128]})
        rating = decimal_value(values.get("rating", ""))
        scale = decimal_value(values.get("rating_scale", ""))
        if rating is not None and scale is not None and scale > 0 and not 0 <= rating <= scale:
            emit("RATING_RANGE", "rating", True, {"declared_scale": scale, "rating": rating})

    def _relationships(self, result: Profile, tables: Mapping[str, list[AlignedRow]]) -> None:
        parents: dict[tuple[str, str], dict[str, list[AlignedRow]]] = {}
        for table, rows in tables.items():
            relationships = self.settings.schema["tables"].get(table, {}).get("foreign_keys", {})
            for column, reference in relationships.items():
                parent, key = reference.split(".")
                if parent not in tables:
                    continue
                if (parent, key) not in parents:
                    index: dict[str, list[AlignedRow]] = defaultdict(list)
                    for row in tables[parent]:
                        if value := row.values.get(key):
                            index[value].append(row)
                    parents[parent, key] = index
                for row in rows:
                    value = row.values.get(column, "")
                    if _null(value, column, self.settings):
                        continue
                    matches = parents[parent, key].get(value, [])
                    ambiguous = len(matches) > 1 and parent != "orders"
                    if not matches or ambiguous:
                        evidence = {"reference": reference, "reason": "ambiguous_parent" if ambiguous else "missing_parent",
                                    "row_id": row.raw.id}
                        result.foreign_key_violations.append(evidence)
                        check = "OUTLET_REFERENCE" if reference == "outlets.outlet_id" else "FOREIGN_KEY"
                        self._emit(result, row.source, check, column, (row.raw.id,), True, evidence)
                    if reference == "outlets.outlet_id" and len(matches) == 1:
                        self._outlet_name(result, row, matches[0])
                    if table == "order_items" and column == "order_key" and matches:
                        quantity = decimal_value(row.values.get("quantity", ""))
                        if quantity is not None and quantity < 0 and all(
                            self.statuses.get(match.values.get("status", "").casefold()) == "delivered"
                            for match in matches
                        ):
                            self._emit(result, row.source, "NEGATIVE_QUANTITY", "quantity", (row.raw.id,), True,
                                       {"reason": "negative_quantity_on_delivered_order", "quantity": quantity})
        self._order_pairs(result, tables.get("orders", []))

    def _outlet_name(self, result: Profile, row: AlignedRow, reference: AlignedRow) -> None:
        raw_name = row.values.get("outlet_name", "")
        reference_name = reference.values.get("outlet_name", "")
        name, expected = _header_key(raw_name), _header_key(reference_name)
        if not name or not expected:
            return
        similarity = Levenshtein.normalized_similarity(name, expected)
        hit = name != expected and similarity >= self.settings.rules["blocking"]["outlet_name_similarity"]
        self._emit(result, row.source, "OUTLET_NAME_REFERENCE", "outlet_name", (row.raw.id,), hit,
                   {"reference_row_id": reference.raw.id, "similarity": similarity, "review_required": True},
                   text=raw_name, signals=(similarity, float(name == expected)))

    def _order_pairs(self, result: Profile, orders: list[AlignedRow]) -> None:
        exact: dict[tuple[str, ...], list[AlignedRow]] = defaultdict(list)
        comparable: dict[tuple[str, ...], list[AlignedRow]] = defaultdict(list)
        limit = self.settings.rules["blocking"]["max_block_members"]
        for row in orders:
            values = row.values
            external, namespace = values.get("external_order_id", ""), values.get("order_namespace", "")
            outlet, channel = values.get("outlet_id", ""), values.get("channel", "")
            if not namespace:
                namespace = f"{channel}/{outlet}" if outlet and channel else row.source.key
            if external and not _null(external, "external_order_id", self.settings):
                exact[namespace, outlet, channel, external].append(row)
            stamp, amount = values.get("placed_at", ""), values.get("gross_amount", "")
            if outlet and channel and iso_value(stamp) is not None and decimal_value(amount) is not None:
                comparable[namespace, outlet, channel, stamp, amount].append(row)

        seen: set[tuple[str, str]] = set()
        for matching_id, blocks in ((True, exact), (False, comparable)):
            for block in blocks.values():
                if len(block) < 2:
                    continue
                if matching_id:
                    result.duplicate_blocks.append({"row_ids": [row.raw.id for row in block],
                                                    "comparison_truncated": len(block) > limit})
                for left, right in combinations(block[:limit], 2):
                    pair = tuple(sorted((left.raw.id, right.raw.id)))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    a, b = left.values, right.values
                    a_status = self.statuses.get(a.get("status", "").strip().casefold())
                    b_status = self.statuses.get(b.get("status", "").strip().casefold())
                    same_status = bool(a_status and a_status == b_status)
                    a_stamp, b_stamp = a.get("placed_at", ""), b.get("placed_at", "")
                    a_time, b_time = iso_value(a_stamp), iso_value(b_stamp)
                    same_time = bool(a_stamp and a_stamp == b_stamp) or (a_time is not None and a_time == b_time)
                    time_compatible = same_time or a_time is None or b_time is None
                    independent = left.source.key != right.source.key
                    compatible_version = not (a_status and b_status and not same_status) and time_compatible
                    evidence = {"candidate_refs": pair, "same_stable_id": matching_id, "same_timestamp": same_time,
                                "status_compatible": compatible_version, "independent_sources": independent,
                                "review_required": True}
                    self._emit(result, left.source, "REPEATED_ORDER_KEY", "external_order_id", pair,
                               matching_id and compatible_version, evidence, key=("pair", *pair, "external_order_id"),
                               signals=(float(matching_id), float(compatible_version), float(same_time), float(independent)))
                    if matching_id and independent and time_compatible and a_status and b_status:
                        hit = a_status != b_status and same_time
                        context = {**evidence, "status_candidates": [a_status, b_status], "temporal_anchor": same_time}
                        if hit:
                            result.conflicts.append(context)
                        self._emit(result, left.source, "STATUS_DISAGREEMENT", "status", pair, hit, context,
                                   key=("pair", *pair, "status"),
                                   signals=(1.0, float(same_status), float(same_time), 1.0))

    def _outliers(self, result: Profile, orders: Sequence[AlignedRow]) -> None:
        grouped: dict[tuple[str, ...], list[tuple[AlignedRow, float]]] = defaultdict(list)
        config = self.settings.rules["outliers"]
        for row in orders:
            values = row.values
            outlet, channel = values.get("outlet_id"), values.get("channel")
            number = decimal_value(values.get("gross_amount", ""))
            if outlet and channel and number is not None:
                # A source boundary avoids assuming financial definitions agree.
                grouped[row.source.key, outlet, channel, values.get("currency", "")].append((row, number))
        for cohort, rows in grouped.items():
            if len(rows) < config["min_group_size"]:
                continue
            raw = np.array([value for _, value in rows])
            q1, median, q3 = map(float, np.quantile(raw, [0.25, 0.5, 0.75]))
            iqr, mad = q3 - q1, float(np.median(np.abs(raw - median)))
            result.amount_groups.append({"source": cohort[0], "outlet": cohort[1], "channel": cohort[2],
                                         "currency": cohort[3], "n": len(rows), "median": median,
                                         "iqr": iqr, "mad": mad, "variation_available": bool(iqr or mad)})
            for row, value in rows:
                multiplier = config["iqr_multiplier"]
                iqr_hit = bool(iqr and (value < q1 - multiplier * iqr or value > q3 + multiplier * iqr))
                z = 0.6745 * abs(value - median) / mad if mad else None
                mad_hit = z is not None and z > config["mad_z"]
                hit = (iqr_hit and mad_hit) if iqr and mad else iqr_hit or mad_hit
                self._emit(result, row.source, "GROUP_AMOUNT_OUTLIER", "gross_amount", (row.raw.id,), hit,
                           {"interpretation": "anomaly_flag", "n": len(rows), "median": median, "iqr": iqr,
                            "mad": mad, "iqr_flag": iqr_hit, "mad_flag": mad_hit, "robust_z": z},
                           text=row.values["gross_amount"], currency=bool(cohort[3]),
                           signals=(min(abs(value - median) / iqr, 20.0) / 20 if iqr else 0.0,
                                    min(z or 0.0, 20.0) / 20, float(iqr_hit), float(mad_hit)))
