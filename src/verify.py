"""Independently measure quality and enforce verification gates."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from hashlib import file_digest
from pathlib import Path

from src.contracts import Issue, QualityReport
from src.ingest import _header_key
from src.integrate import AuditEntry, CandidateSnapshot, _digest
from src.order_replays import authoritative_line_totals, order_gross, same_keyed_replay
from src.profile import AMOUNTS, CURRENCY, Settings
from src.quality import DataQuality
from src.verification_values import amount, date_options, temporal

WEIGHTS = {"C": .20, "V": .20, "S": .20, "U": .15, "P": .25}
MIN_SCORE = .95
TOLERANCE = Decimal("0.01")
ADVISORY = {"ANOMALY_AMOUNT_SPIKE"}
GATE_NAMES = {"raw_sha256", "row_accounting", "protected_fields", "grain_outlet_integrity", "financial_residual"}


@dataclass(frozen=True)
class Intake:
    """Stage-one evidence against which every candidate is verified."""

    original: CandidateSnapshot
    raw_hashes: Mapping[Path, str]
    n_input: int
    parsed_ids: frozenset[str]
    quarantine: Mapping[str, str] = field(default_factory=dict)
    complete_item_ledger: bool = False
    formulas: frozenset[tuple[str, str]] = frozenset()
    source_grains: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Gate:
    """One hard gate with its independently observed evidence."""

    passed: bool
    evidence: object


@dataclass(frozen=True)
class Verification:
    """Quality contract and evidence used for reporting and publication."""

    quality: QualityReport
    gates: Mapping[str, Gate]
    reconciliation: tuple[dict, ...]
    issues: tuple[Issue, ...]
    row_dispositions: Mapping[str, str]
    dimensions: Mapping[str, tuple[int, int]]
    suspected_duplicates: int
    estimates: int
    data_quality: DataQuality

    @property
    def committable(self) -> bool:
        return (self.quality.score >= MIN_SCORE and self.gates.keys() == GATE_NAMES and
                all(gate.passed for gate in self.gates.values()) and not self.quality.remaining_issues)


def check_raw(evidence: Mapping[Path, str]) -> Gate:
    """Rehash original files, including immediately before master publication."""

    result = []
    for path, expected in evidence.items():
        try:
            with path.open("rb") as stream:
                observed = file_digest(stream, "sha256").hexdigest()
        except OSError:
            observed = None
        result.append({"file": path.name, "expected_sha256": expected, "observed_sha256": observed})
    return Gate(bool(result) and all(x["expected_sha256"] == x["observed_sha256"] for x in result), result)


def _date(value: str, order: str | None = None) -> str | None:
    options = date_options(value)
    distinct = set(options.values())
    if "ISO" in options:
        return options["ISO"]
    if order:
        return options.get(order.upper())
    return next(iter(distinct)) if len(distinct) == 1 else None


def _money(values: Mapping[str, str], field: str, policy_currency: str = "") -> tuple[str, Decimal] | None:
    return amount(values.get(field, ""), values.get("currency", "") or policy_currency)


def _order_identity(values: Mapping[str, str]) -> tuple[str, ...]:
    parts = tuple(values.get(key, "").strip() for key in ("outlet_id", "channel", "external_order_id"))
    namespace = values.get("order_namespace", "").strip()
    return (namespace, *parts) if all(parts) else ()


def verify(intake: Intake, candidate: CandidateSnapshot, *, issues: Sequence[Issue] = (),
           audit: Sequence[AuditEntry] = (), open_reviews: Sequence[str] = (),
           settings: Settings | None = None) -> Verification:
    """Verify actual candidate state without consulting worker confidence."""

    settings = settings or Settings.load()
    schema = settings.schema
    original = intake.original
    baseline = {key: row for key, row in original.records.items() if row.source_row is not None}
    rows = {key: row for key, row in candidate.records.items() if row.source_row is not None}
    changes = {(item.row_id, item.field): item for item in audit if item.status == "applied"}
    provenance = set(schema["record_provenance"]["immutable"])
    protected_errors = []
    integrity_errors = []
    financial_errors = []
    protected_coordinates = set()
    changed_protected = set()
    full_values = {key: dict(row.values) for key, row in rows.items()}
    authorized_additions = {}
    blockers = set(open_reviews) | {f"formula:{row}:{column}" for row, column in intake.formulas}
    status_labels = settings.aliases["values"]["orders"]["status"]
    status_lookup = {alias.casefold(): label for label, aliases in status_labels.items()
                     for alias in (label, *aliases)}
    for row_id, annotations in candidate.annotations.items():
        descriptor = candidate.records[row_id]
        if mapping := annotations.get("__schema_mapping__"):
            entry = changes.get((row_id, "__schema_mapping__"))
            prior = original.records.get(row_id)
            header = descriptor.values.get("header", "")
            aliases = settings.aliases["headers"].get(descriptor.table, {}).get(mapping, ())
            policy = original.policies.get(descriptor.source)
            declared = dict(policy.mappings).get(header) if policy else None
            reviewed = entry is not None and entry.evidence.get("review_decision") in {"approve", "edit"}
            aliases_match = _header_key(header) in {_header_key(alias) for alias in aliases}
            supported = (declared == mapping or _header_key(header) == _header_key(str(mapping)) or
                         (aliases_match and (reviewed or mapping not in {"gross_amount", "net_sales", "payout"})))
            if (descriptor.source_row is not None or prior != descriptor or entry is None or entry.after != mapping
                    or not supported or mapping not in schema["tables"].get(descriptor.table, {}).get("fields", ())):
                integrity_errors.append((row_id, "invalid_schema_mapping"))
            else:
                coordinate = (descriptor.source, descriptor.table, mapping)
                if coordinate in authorized_additions:
                    integrity_errors.append((row_id, "duplicate_schema_target"))
                authorized_additions[coordinate] = descriptor.values.get("header")
        for name, value in annotations.items():
            if name not in {"__schema_mapping__", "__anomaly_flag__", "delivery_minutes_estimated",
                            "duplicate_of", "outlet_link"} and not name.endswith("_typed"):
                integrity_errors.append((row_id, name, "unknown_annotation"))
            entry = changes.get((row_id, name))
            if entry is None or entry.after != value or type(entry.after) is not type(value):
                integrity_errors.append((row_id, name, "annotation_missing_audit"))
            if name == "__anomaly_flag__" and (descriptor.table != "orders" or value is not True):
                integrity_errors.append((row_id, name, "invalid_anomaly_flag"))
            if name == "delivery_minutes_estimated" and (
                descriptor.table != "orders" or descriptor.values.get("delivery_minutes", "").strip().casefold()
                not in {"", "?", "null", "unknown", "none"} or type(value) not in (float, int) or not 0 <= value <= 240
            ):
                integrity_errors.append((row_id, name, "invalid_estimate"))
            if not name.endswith("_typed"):
                continue
            field_name = name.removesuffix("_typed")
            if row_id not in rows or not isinstance(value, str):
                protected_errors.append((row_id, name, "invalid_shadow_coordinate"))
                continue
            policy = original.policies.get(descriptor.source)
            raw = descriptor.values.get(field_name, "")
            kind = schema["shadow_types"].get(descriptor.table, {}).get(field_name)
            if kind == "iso_temporal":
                interpreted = _date(raw, policy.date_order if policy else None)
                actual = temporal(value)
                reviewed = entry is not None and bool(entry.evidence.get("human_date_confirmation"))
                valid = actual is not None and (actual == interpreted or
                         (reviewed and interpreted is None and actual in date_options(raw).values()))
            elif kind == "decimal":
                numbers = _money(descriptor.values, field_name, policy.currency or "" if policy else "")
                normalized = amount(value)
                valid = numbers is not None and normalized is not None and normalized == ("unspecified", numbers[1])
            else:
                valid = False
            if (row_id, field_name) in intake.formulas:
                valid = False
            if valid:
                full_values[row_id][field_name] = value
            else:
                protected_errors.append((row_id, name, "shadow_disagrees_with_source"))
                changed_protected.add((row_id, field_name))
                if field_name in AMOUNTS:
                    financial_errors.append((row_id, field_name, "invalid_financial_shadow"))
    for row_id, before in baseline.items():
        prior = before.values
        current = rows.get(row_id)
        forbidden = provenance | set(schema["tables"][before.table].get("protected_fields", ()))
        protected_coordinates.update((row_id, name) for name in forbidden & prior.keys())
        different = {name for name in forbidden & prior.keys()
                     if current is None or prior[name] != current.values.get(name)}
        changed_protected.update((row_id, name) for name in different)
        protected_errors.extend((row_id, name, "protected_value_changed") for name in sorted(different))
        if current is None:
            continue
        if (before.table, before.source, before.source_row) != (current.table, current.source, current.source_row):
            integrity_errors.append((row_id, "grain_or_provenance_changed"))
        for name in sorted(prior.keys() | current.values.keys()):
            if prior.get(name) == current.values.get(name):
                continue
            alias = authorized_additions.get((before.source, before.table, name))
            canonical_copy = (name not in prior and alias is not None and alias in prior
                              and prior[alias] == current.values.get(name))
            entry = changes.get((row_id, name))
            if canonical_copy:
                continue
            if name in forbidden or entry is None or entry.after != current.values.get(name):
                protected_errors.append((row_id, name, "unauthorized_observed_change"))
                continue
            value = current.values.get(name)
            if before.table != "orders" or name != "status" or value not in status_labels:
                protected_errors.append((row_id, name, "unsupported_observed_replacement"))
            elif entry.worker_id == "W4" and status_lookup.get(prior.get(name, "").strip().casefold()) != value:
                protected_errors.append((row_id, name, "replacement_differs_from_dictionary_evidence"))
            elif entry.worker_id == "W8":
                peers = entry.evidence.get("reference_row_ids", ())
                identities = _order_identity(prior)
                source_policy = original.policies.get(before.source)
                anchor = _date(full_values[row_id].get("placed_at", ""),
                               source_policy.date_order if source_policy else None)
                witnesses = set()
                authority = contradiction = False
                for other_key in [row_id, *(peers if isinstance(peers, (list, tuple)) else ())]:
                    if not isinstance(other_key, str) or (peer := baseline.get(other_key)) is None:
                        continue
                    policy = original.policies.get(peer.source)
                    stamp = _date(full_values.get(other_key, {}).get("placed_at", ""),
                                  policy.date_order if policy else None)
                    if (not identities or _order_identity(peer.values) != identities or peer.table != before.table
                            or not anchor or stamp != anchor):
                        continue
                    peer_status = status_lookup.get(peer.values.get("status", "").strip().casefold())
                    authoritative = bool(policy and name in policy.authoritative_fields)
                    if peer_status == value:
                        witnesses.add(peer.source)
                        authority |= authoritative
                    elif peer_status in status_labels:
                        contradiction |= authoritative
                if contradiction or not (authority or len(witnesses) >= 2):
                    protected_errors.append((row_id, name, "replacement_lacks_independent_status_evidence"))
            elif entry.worker_id != "W4":
                protected_errors.append((row_id, name, "unsupported_replacement_authority"))
    if (candidate.source_hashes != original.source_hashes or candidate.policies != original.policies or
        {key: row for key, row in candidate.records.items() if row.source_row is None} !=
        {key: row for key, row in original.records.items() if row.source_row is None}):
        integrity_errors.append(("snapshot", "source_metadata_changed"))
    if not baseline and intake.n_input:
        integrity_errors.append(("snapshot", "no_input_rows_with_resolved_grain"))

    def known(value: str) -> bool:
        return bool(value.strip() and value.strip().casefold() not in settings.nulls)

    duplicates = set()
    index: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    brand_at_venue = defaultdict(set)
    grain_keys = defaultdict(list)
    for key, row in rows.items():
        values = row.values
        for column in schema["tables"].get(row.table, {}).get("key", ()):
            if values.get(column):
                index[row.table, column][values[column]].append(key)
        if row.table == "outlets" and all(values.get(name) for name in ("brand_id", "venue_id", "outlet_id")):
            brand_at_venue[values["brand_id"], values["venue_id"]].add(values["outlet_id"])
        if row.table not in schema["tables"]:
            integrity_errors.append((key, "unknown_grain"))
        grain = intake.source_grains.get(row.source)
        if row.table == "settlements" and grain in {"one payout", "one settlement line"}:
            columns = (("channel", "settlement_id", "settlement_line_id") if grain == "one settlement line"
                       else ("channel", "settlement_id"))
            grain_identity = tuple(values.get(column, "") for column in columns)
            required = grain_identity[1:]
            if not all(map(known, required)) or grain == "one payout" and known(values.get("settlement_line_id", "")):
                integrity_errors.append((key, "settlement_row_disagrees_with_declared_grain"))
            else:
                grain_keys[row.source, row.table, grain_identity].append(key)
        if row.table in {"order_items", "listings"}:
            columns = schema["tables"][row.table]["key"]
            identity = tuple(values.get(column, "") for column in columns)
            if all(map(known, identity)):
                grain_keys[row.source, row.table, identity].append(key)
    for (_, table, _), matches in sorted(grain_keys.items()):
        if len(matches) > 1:
            integrity_errors.append((table, "repeated_grain_key", matches))
    for identity, outlet_ids in sorted(brand_at_venue.items()):
        if len(outlet_ids) > 1:
            integrity_errors.append((*identity, "conflicting_outlet_identity"))
    for outlet, keys in index["outlets", "outlet_id"].items():
        identities = {(rows[key].values.get("brand_id"), rows[key].values.get("venue_id")) for key in keys}
        if len(identities) > 1:
            integrity_errors.append((outlet, "one_outlet_id_refers_to_distinct_locations_or_brands"))

    def duplicate_signature(key: str) -> tuple | None:
        row = rows[key]
        if row.table != "orders":
            return None
        values = full_values[key]
        identity = _order_identity(values)
        if identity and not identity[0]:
            identity = (row.source, *identity[1:])
        policy = original.policies.get(row.source)
        stamp = _date(values.get("placed_at", ""), policy.date_order if policy else None)
        financial = tuple((name, _money(row.values, name, (policy.currency or "") if policy else ""))
                          for name in sorted(AMOUNTS & row.values.keys()) if known(row.values[name]))
        status = status_lookup.get(values.get("status", "").strip().casefold())
        if not (identity and stamp and status and any(name == "gross_amount" for name, _ in financial)
                and all(parsed is not None for _, parsed in financial)):
            return None
        return identity, stamp, status, financial

    version_totals = authoritative_line_totals(original.records, original.policies, intake.formulas)
    for key, meta in candidate.annotations.items():
        if key not in rows:
            if "duplicate_of" in meta or "outlet_link" in meta:
                integrity_errors.append((key, "link_targets_header"))
            continue
        row = rows[key]
        duplicate = meta.get("duplicate_of")
        if duplicate is not None:
            target = rows.get(duplicate) if isinstance(duplicate, str) else None
            entry = changes.get((key, "duplicate_of"))
            verified = False
            if (target is not None and target.id != key and entry is not None and entry.after == duplicate
                    and entry.action == "soft_duplicate"
                    and not candidate.annotations.get(target.id, {}).get("duplicate_of")):
                if row.values.get("order_key") or target.values.get("order_key"):
                    verified = same_keyed_replay(row, target, settings, original.policies,
                                                version_totals.get(row.values.get("order_key", "")))
                else:
                    signature = duplicate_signature(key)
                    verified = signature is not None and duplicate_signature(target.id) == signature
            if verified:
                duplicates.add(key)
            else:
                integrity_errors.append((key, "unsafe_duplicate_link"))
        link = meta.get("outlet_link")
        if link is not None:
            target = rows.get(link) if isinstance(link, str) else None
            policy = original.policies.get(row.source)
            reference = original.policies.get(target.source) if target else None
            if (target is None or target.id == key or row.table not in {"outlets", "listings"}
                    or target.table not in {"outlets", "listings"} or "outlets" not in {row.table, target.table}
                    or not policy or not reference or not policy.outlet_namespace
                    or policy.outlet_namespace != reference.outlet_namespace
                    or not row.values.get("outlet_id") or row.values["outlet_id"] != target.values.get("outlet_id")
                    or any(row.values.get(name) and target.values.get(name) and row.values[name] != target.values[name]
                           for name in ("brand_id", "venue_id"))
                    or candidate.annotations.get(target.id, {}).get("outlet_link") or (key, "outlet_link") not in changes):
                integrity_errors.append((key, "unsafe_outlet_link"))

    complete = valid = observed = expected = 0
    semantic_failures = []
    checks: list[bool] = []
    business_checks: list[bool] = []
    formatting_only_failures = 0
    affected = set(intake.quarantine) | {row for row, _ in intake.formulas}
    source_status_groups = defaultdict(list)
    original_outlets = defaultdict(list)
    for raw in baseline.values():
        if raw.table == "outlets" and known(raw.values.get("outlet_id", "")):
            original_outlets[raw.values["outlet_id"]].append(raw)
        if raw.table != "orders":
            continue
        identity = _order_identity(raw.values)
        policy = original.policies.get(raw.source)
        if identity and identity[0] and (stamp := _date(raw.values.get("placed_at", ""), policy.date_order if policy else None)):
            if status_lookup.get(raw.values.get("status", "").strip().casefold()):
                source_status_groups[identity, stamp].append(raw)
    baseline_tables = {row.table for row in baseline.values()}
    denominators = defaultdict(set)
    for row in baseline.values():
        denominators[row.source, row.table].update(set(row.values) & set(schema["tables"][row.table]["fields"]))
    for key, raw in baseline.items():
        spec = schema["tables"][raw.table]
        current = rows.get(key)
        current_raw = current.values if current else {}
        values = full_values.get(key, {})
        policy = original.policies.get(raw.source)
        currency = (policy.currency or "") if policy else ""
        fields = (denominators[raw.source, raw.table] | set(schema["required_values"].get(raw.table, ())))
        for name in sorted(fields):
            old = raw.values.get(name, "")
            if (settings.nulls.get(old.strip().casefold()) in {"not_applicable", "not_yet_rated"} or
                    (name == "delivery_minutes" and status_lookup.get(raw.values.get("status", "").casefold()) == "cancelled")):
                continue
            expected += 1
            now = current_raw.get(name, "")
            complete += int(known(now))
            if not known(now):
                affected.add(key)
            if name in schema["required_values"].get(raw.table, ()) and not known(now):
                semantic_failures.append(f"missing_key:{key}:{name}")
            if not known(old):
                continue
            observed += 1
            resolved = values.get(name, "")
            kind = schema["shadow_types"].get(raw.table, {}).get(name)
            ok = known(resolved)
            if kind == "iso_temporal":
                ok = _date(resolved, policy.date_order if policy else None) is not None
            elif kind == "decimal":
                ok = (_money(current_raw, name, currency) is not None and
                      (amount(resolved) is not None or name in AMOUNTS and resolved != now))
            elif name == "status" and raw.table == "orders":
                ok = resolved.strip().casefold() in status_labels
            valid += int(ok)
            if ok and name in AMOUNTS and CURRENCY.search(resolved.strip()):
                formatting_only_failures += 1
                affected.add(key)
            if not ok:
                affected.add(key)
                semantic_failures.append(f"invalid:{key}:{name}")
        for column, parent in sorted(spec.get("foreign_keys", {}).items()):
            parent_table, parent_field = parent.split(".")
            if parent_table not in baseline_tables or not known(raw.values.get(column, "")):
                continue
            matching = index[parent_table, parent_field].get(values.get(column, ""), ())
            retained = set(matching) - duplicates
            ok = len(retained) == 1 or (parent_table == "outlets" and bool(retained) and
                len({(rows[peer].values.get("brand_id"), rows[peer].values.get("venue_id")) for peer in retained}) == 1)
            checks.append(ok)
            if not ok:
                affected.add(key)
                reason = "ambiguous_foreign_key" if retained else "missing_foreign_key"
                integrity_errors.append((key, column, reason))
        for fields_to_check, mode in ((("quantity", "unit_price", "line_total"), "line_total"),
                                      (("rating", "rating_scale"), "rating")):
            if not all(known(raw.values.get(name, "")) for name in fields_to_check):
                continue
            numbers = [_money(current_raw, name, currency) for name in fields_to_check]
            ok = all(number is not None for number in numbers)
            if ok:
                amounts = [number[1] for number in numbers]
                if mode == "rating":
                    ok = 0 <= amounts[0] <= amounts[1] and amounts[1] > 0
                else:
                    ok = amounts[0] >= 0 and abs(amounts[0] * amounts[1] - amounts[2]) <= TOLERANCE
            checks.append(ok)
            if not ok:
                affected.add(key)
                if mode == "line_total":
                    financial_errors.append((key, "line_total_disagrees_with_quantity_times_unit_price"))
                else:
                    semantic_failures.append(f"rating_range:{key}")

    for key, raw in baseline.items():
        if raw.table not in {"orders", "listings"}:
            continue
        outlet = raw.values.get("outlet_id", "")
        name = raw.values.get("outlet_name", "")
        matching = original_outlets.get(outlet, ())
        if len(matching) != 1 or not known(name) or not known(matching[0].values.get("outlet_name", "")):
            continue
        observed_name = full_values.get(key, {}).get("outlet_name", "")
        reference = full_values.get(matching[0].id, {}).get("outlet_name", "")
        agrees = bool(_header_key(observed_name)) and _header_key(observed_name) == _header_key(reference)
        business_checks.append(agrees)
        if not agrees:
            affected.add(key)
    for versions in source_status_groups.values():
        if len({row.source for row in versions}) < 2:
            continue
        retained = [row.id for row in versions if row.id not in duplicates]
        reported = {status_lookup.get(full_values.get(key, {}).get("status", "").strip().casefold())
                    for key in retained}
        agrees = len(reported) == 1 and None not in reported
        business_checks.append(agrees)
        if not agrees:
            affected.update(retained)

    totals = defaultdict(lambda: [Decimal(0), Decimal(0), Decimal(0)])
    unknown = set()
    for snapshot_rows, position in ((baseline, 0), (rows, 1)):
        for key, row in snapshot_rows.items():
            policy = original.policies.get(row.source)
            for name in sorted(AMOUNTS & row.values.keys()):
                if not known(row.values[name]):
                    continue
                parsed = _money(row.values, name, (policy.currency or "") if policy else "")
                if parsed is None:
                    unknown.add((key, name))
                    continue
                unit, value = parsed
                ledger = totals[row.source, row.table, name, unit]
                if position == 1 and key in duplicates:
                    ledger[2] -= value
                else:
                    ledger[position] += value
    reconciliation = []
    for (source, table, name, unit), (before, after, explained) in sorted(totals.items()):
        residual = (after - before) - explained
        reconciliation.append({"source": source, "table": table, "field": name, "currency": unit,
                               "baseline": str(before), "candidate": str(after),
                               "explained_corrections": str(explained), "residual": str(residual)})
        if abs(residual) > TOLERANCE:
            financial_errors.append((source, table, name, unit, "unexplained_residual", str(residual)))
    if intake.complete_item_ledger:
        line_sums = defaultdict(Decimal)
        for key, row in rows.items():
            if row.table == "order_items":
                line = _money(row.values, "line_total")
                if line is None or not row.values.get("order_key"):
                    financial_errors.append((key, "declared_ledger_line_invalid"))
                else:
                    line_sums[row.values["order_key"], line[0]] += line[1]
        for key, original_row in baseline.items():
            if original_row.table != "orders":
                continue
            values = rows[key].values if key in rows else {}
            gross = _money(values, "gross_amount")
            ledger_key = (values.get("order_key"), gross[0] if gross else None)
            ok = gross is not None and ledger_key in line_sums and abs(line_sums[ledger_key] - gross[1]) <= TOLERANCE
            checks.append(ok)
            if not ok:
                affected.add(key)
                financial_errors.append((key, "declared_item_ledger_does_not_reconcile"))

    retained_issues = []
    suspected = set()
    unresolved_versions = {}
    for order_key, matches in index["orders", "order_key"].items():
        members = sorted(set(matches) - duplicates)
        if len(members) <= 1:
            continue
        unresolved_versions[order_key] = members
        integrity_errors.append((order_key, "multiple_retained_order_versions"))
    for issue in issues:
        if issue.code == "DUPLICATE_EXPORT_ROW":
            observations = issue.evidence.get("observations", [])
            outstanding = [event for event in observations if len(set(event["row_ids"]) - duplicates) > 1]
            if observations and not outstanding:
                continue
            if outstanding:
                pending_ids = sorted({key for event in outstanding for key in event["row_ids"] if key not in duplicates})
                issue = issue.model_copy(update={"row_ids": pending_ids,
                                                 "evidence": {**issue.evidence, "observations": outstanding}})
            suspected.update(set(issue.row_ids) - duplicates)
        retained_issues.append(issue)
        if issue.code not in ADVISORY:
            blockers.add(issue.id)
    for order_key, members in sorted(unresolved_versions.items()):
        versions = [rows[key].values for key in members]
        fields = sorted(field for field in set().union(*versions)
                        if len({values.get(field) for values in versions}) > 1)
        details = {
            "reason": "unresolved_order_versions", "order_key": order_key, "conflicting_fields": fields,
            "versions": [{"row_id": key, "source": rows[key].source,
                          "observed": {field: rows[key].values.get(field) for field in fields}}
                         for key in members],
        }
        if total := version_totals.get(order_key):
            details["confirmed_line_gross"] = {"currency": total[0], "amount": str(total[1])}
        identifier = _digest([candidate.id, "unresolved_order_versions", order_key])
        retained_issues.append(Issue(id=identifier, snapshot=candidate.id, code="DUPLICATE_EXPORT_ROW",
                                     table="orders", row_ids=members, column="order_key", evidence=details, score=1.))
        blockers.add(identifier)
        suspected.update(members)
    for key, row in rows.items():
        if row.table != "orders" or key in duplicates:
            continue
        order_key = row.values.get("order_key", "")
        total = version_totals.get(order_key)
        if (total is None or order_key in unresolved_versions
                or order_gross(row, original.policies.get(row.source)) == total):
            continue
        identifier = _digest([candidate.id, "authoritative_ledger_mismatch", key])
        retained_issues.append(Issue(
            id=identifier, snapshot=candidate.id, code="ANOMALY_AMOUNT_SPIKE", table="orders",
            row_ids=[key], column="gross_amount", score=1.,
            evidence={"reason": "authoritative_ledger_mismatch", "order_key": order_key,
                      "confirmed_line_gross": {"currency": total[0], "amount": str(total[1])}},
        ))
        blockers.add(identifier)
    flagged = {key for issue in retained_issues for key in issue.row_ids}
    dispositions = {key: ("excluded" if key in duplicates else "flagged"
                          if key in flagged or candidate.annotations.get(key, {}).get("__anomaly_flag__") is True
                          else "kept") for key in rows}
    dispositions.update(dict.fromkeys(intake.quarantine, "quarantined"))
    row_ok = (len(dispositions) == intake.n_input and rows.keys() == intake.parsed_ids == baseline.keys()
              and not intake.parsed_ids.intersection(intake.quarantine))
    protected_total = len(protected_coordinates)
    protected_changed = len(protected_coordinates & changed_protected)
    gates = {
        "raw_sha256": check_raw(intake.raw_hashes),
        "row_accounting": Gate(row_ok, {"input": intake.n_input, "parsed": len(rows),
                                       "dispositions": dict(Counter(dispositions.values())),
                                       "missing": sorted(intake.parsed_ids - rows.keys()),
                                       "unexpected": sorted(rows.keys() - intake.parsed_ids)}),
        "protected_fields": Gate(not protected_errors, {"checked": protected_total, "errors": protected_errors}),
        "grain_outlet_integrity": Gate(not integrity_errors, {"errors": integrity_errors}),
        "financial_residual": Gate(not financial_errors, {"errors": financial_errors, "compared_totals": len(totals),
                                  "unparseable_amounts": sorted(unknown), "absolute_tolerance": str(TOLERANCE),
                                  "applicable": bool(totals or unknown or intake.complete_item_ledger)}),
    }
    blockers.update(f"quarantine:{key}" for key in intake.quarantine)
    blockers.update(f"unparseable_amount:{key}:{name}" for key, name in unknown)
    blockers.update(semantic_failures)
    if not rows:
        blockers.add("empty_parsed_input")
    eligible = {key for key, row in baseline.items() if row.table == "orders" and
                any(known(row.values.get(name, "")) for name in ("external_order_id", "order_key"))}
    confirmed = Counter(signature for key in eligible & rows.keys() - duplicates
                        if (signature := duplicate_signature(key)) is not None)
    extra_records = sum(count - 1 for count in confirmed.values())
    dimensions = {"C": (complete, expected), "V": (valid, observed), "S": (sum(checks), len(checks)),
                  "U": (len(eligible) - extra_records, len(eligible)),
                  "P": (protected_total - protected_changed, protected_total)}
    metrics = {name: numerator / denominator if denominator else None
               for name, (numerator, denominator) in dimensions.items()}
    applicable_weight = sum(WEIGHTS[name] for name in WEIGHTS if metrics[name] is not None)
    quality_score = (sum(WEIGHTS[name] * metrics[name] for name in WEIGHTS if metrics[name] is not None) /
                     applicable_weight if applicable_weight else 0.0)
    failures = [key for key, gate in gates.items() if not gate.passed]
    status = "REJECTED" if failures else "VERIFIED" if quality_score >= MIN_SCORE and not blockers else "PARTIAL"
    quality = QualityReport(snapshot=candidate.id, score=quality_score, metrics=metrics, hard_failures=failures,
                            gates_passed=not failures, remaining_issues=sorted(blockers), status=status)
    schema_checks = []
    for descriptor in original.records.values():
        if descriptor.source_row is not None:
            continue
        header = _header_key(descriptor.values["header"])
        fields = schema["tables"][descriptor.table]["fields"]
        aliases = settings.aliases["headers"].get(descriptor.table, {})
        policy = original.policies.get(descriptor.source)
        declared = dict(policy.mappings).get(descriptor.values["header"]) if policy else None
        for target in fields:
            if (header == _header_key(target) or declared == target or
                    header in {_header_key(alias) for alias in aliases.get(target, ())}):
                coordinate = (descriptor.source, descriptor.table, target)
                schema_checks.append(header == _header_key(target) or
                                     authorized_additions.get(coordinate) == descriptor.values["header"])
                break
    sites = set()
    for issue in retained_issues:
        if issue.id not in blockers:
            continue
        affected.update(issue.row_ids)
        sites.update((issue.code, issue.column, row) for row in issue.row_ids)
        if not issue.row_ids:
            for event in issue.evidence.get("observations", []):
                header = event.get("details", {}).get("raw_header")
                sites.add((issue.code, issue.column, issue.evidence.get("source"), header))
    affected.update(key for key, _ in unknown)
    affected.update(intake.parsed_ids - rows.keys())
    affected.update(row for row, _ in changed_protected)
    for failure in (*integrity_errors, *financial_errors):
        affected.update(value for value in failure if isinstance(value, str) and value in baseline)
    # A safely excluded replay is accounted for as a resolved input record.
    affected = (affected & (intake.parsed_ids | intake.quarantine.keys())) - duplicates
    data_quality = DataQuality(
        {"C": dimensions["C"], "V": (valid - formatting_only_failures, observed),
         "S": (sum(checks) + sum(business_checks), len(checks) + len(business_checks)),
         "U": dimensions["U"], "H": (sum(schema_checks), len(schema_checks))},
        (intake.n_input - len(affected), intake.n_input), frozenset(sites),
    )
    return Verification(quality, gates, tuple(reconciliation), tuple(retained_issues), dispositions,
                        dimensions, len(suspected), sum("delivery_minutes_estimated" in a
                                                        for a in candidate.annotations.values()), data_quality)
