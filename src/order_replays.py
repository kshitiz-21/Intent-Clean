"""Source-evidence checks for canonicalizing redundant keyed order observations."""

from collections import defaultdict
from collections.abc import Mapping
from decimal import Decimal

from src.profile import AMOUNTS, Settings
from src.verification_values import amount, date_options
from src.workers.base import Record, SourcePolicy

IDENTITY = ("order_key", "order_namespace", "outlet_id", "channel", "external_order_id")


def replay_signature(row: Record, settings: Settings, policy: SourcePolicy | None,
                     *, compare_gross: bool = True) -> tuple | None:
    """Compare complete observations without guessing a date or discarding conflicting facts."""

    values = row.values
    if row.table != "orders" or row.source_row is None:
        return None
    identity = tuple(values.get(field, "") for field in IDENTITY)
    if not all(value.strip() and value.strip().casefold() not in settings.nulls for value in identity):
        return None
    if values.get("status", "").strip().casefold() not in settings.aliases["values"]["orders"]["status"]:
        return None

    currency = values.get("currency", "") or (policy.currency or "" if policy else "")
    gross = amount(values.get("gross_amount", ""), currency)
    if gross is None:
        return None
    options = date_options(values.get("placed_at", ""))
    timestamps = set(options.values())
    date_order = (policy.date_order or "").upper() if policy else ""
    timestamp = options.get("ISO") or (options.get(date_order) if date_order else
                                       next(iter(timestamps)) if len(timestamps) == 1 else None)
    if timestamp is None:
        if not options or date_order:
            return None
        # An unresolved timestamp is safe only for an otherwise identical replay in this source.
        timestamp = ("uninterpreted_same_source", row.source, values["placed_at"])

    observed = []
    provenance = set(settings.schema["record_provenance"]["immutable"])
    for field, value in sorted(values.items()):
        if field in (*IDENTITY, "placed_at", "delivery_minutes") or field in provenance:
            continue
        if field == "gross_amount" and not compare_gross:
            continue
        if field in AMOUNTS and value.strip():
            parsed = amount(value, currency)
            if parsed is None:
                return None
            observed.append((field, parsed))
        else:
            observed.append((field, value))
    return identity, timestamp, tuple(observed)


def order_gross(row: Record, policy: SourcePolicy | None) -> tuple[str, Decimal] | None:
    """Read the observed gross in its declared currency."""

    return amount(row.values.get("gross_amount", ""), row.values.get("currency", "")
                  or ((policy.currency or "") if policy else ""))


def authoritative_line_totals(records: Mapping[str, Record], policies: Mapping[str, SourcePolicy],
                              formulas: frozenset[tuple[str, str]] = frozenset()
                              ) -> dict[str, tuple[str, Decimal]]:
    """Recompute totals only for orders with an attested, complete and valid line feed."""

    by_order = defaultdict(list)
    for row in records.values():
        if row.table == "order_items" and row.source_row is not None and row.values.get("order_key"):
            by_order[row.values["order_key"]].append(row)
    totals = {}
    for order_key, lines in by_order.items():
        sources = {row.source for row in lines}
        if len(sources) != 1:
            continue
        policy = policies.get(next(iter(sources)))
        if not policy or "line_total" not in policy.authoritative_fields or not policy.currency:
            continue
        currency = policy.currency.upper()
        identifiers = set()
        total = Decimal(0)
        for line in lines:
            values = line.values
            identifier = values.get("line_id", "").strip()
            qty = amount(values.get("quantity", ""))
            unit = amount(values.get("unit_price", ""), values.get("currency") or currency)
            observed = amount(values.get("line_total", ""), values.get("currency") or currency)
            if (not identifier or identifier in identifiers or not qty or qty[0] != "unspecified" or qty[1] <= 0
                    or not unit or not observed or unit[0] != currency or unit[1] < 0
                    or observed != (currency, qty[1] * unit[1])
                    or any((line.id, field) in formulas for field in ("order_key", "line_id", "quantity",
                                                                     "unit_price", "line_total", "currency"))):
                break
            total += observed[1]
            identifiers.add(identifier)
        else:
            totals[order_key] = (currency, total)
    return totals


def ledger_replay_signature(row: Record, settings: Settings, policy: SourcePolicy | None,
                            total: tuple[str, Decimal] | None) -> tuple | None:
    """Allow a gross disagreement to be considered only with comparable ledger evidence."""

    gross = order_gross(row, policy)
    if total is None or gross is None or gross[0] != total[0]:
        return None
    signature = replay_signature(row, settings, policy, compare_gross=False)
    if signature is None or not isinstance(signature[1], str):
        return None
    return signature


def replay_duration(row: Record, settings: Settings) -> tuple | None:
    """Describe duration evidence separately so a real observation can be preserved."""

    text = row.values.get("delivery_minutes", "").strip()
    if not text or settings.nulls.get(text.casefold()) == "unknown":
        return None
    parsed = amount(text)
    if parsed is not None and parsed[0] == "unspecified" and parsed[1] >= 0:
        return ("observed", parsed[1])
    return ("opaque", text)


def same_keyed_replay(left: Record, right: Record, settings: Settings,
                     policies: Mapping[str, SourcePolicy],
                     total: tuple[str, Decimal] | None = None) -> bool:
    """Require agreement with one distinct representative of the very same key."""

    signature = replay_signature(left, settings, policies.get(left.source))
    source_duration = replay_duration(left, settings)
    retained_duration = replay_duration(right, settings)
    keeps_duration = (source_duration == retained_duration or
                      source_duration is None and retained_duration is not None and retained_duration[0] == "observed")
    if left.id == right.id or not keeps_duration or signature is None:
        return False
    if signature == replay_signature(right, settings, policies.get(right.source)):
        return True
    reference_policy = policies.get(right.source)
    supported = ledger_replay_signature(left, settings, policies.get(left.source), total)
    return (total is not None and order_gross(right, reference_policy) == total and supported is not None
            and supported == ledger_replay_signature(right, settings, reference_policy, total))
