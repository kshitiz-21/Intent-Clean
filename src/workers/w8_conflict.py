"""W8 ranks observed values from matched, concurrent versions."""

from src.profile import iso_value
from src.workers.base import Case, Choice, Record, SourcePolicy, Worker, same
from src.workers.w5_duplicates import same_order_scope


class ConflictWorker(Worker):
    """Propose a supported status while preserving both observed versions."""

    id = "W8"

    def case(self, row: Record, column: str, policy: SourcePolicy, *,
             peers: tuple[tuple[Record, SourcePolicy], ...] = (), **context: object) -> Case | None:
        if row.table != "orders" or column != "status" or not peers:
            return None
        old = row.values.get(column, "").strip().casefold()
        target_time = iso_value(row.values.get("placed_at", ""))
        if target_time is None:
            return None
        choices: dict[str, list[tuple[Record, SourcePolicy]]] = {}
        for other, other_policy in ((row, policy), *peers):
            if other != row and (
                not same_order_scope(row, other)
                or not same(row.values.get("external_order_id", ""), other.values.get("external_order_id", ""))
                or target_time != iso_value(other.values.get("placed_at", ""))
            ):
                continue
            status = other.values.get(column, "").strip().casefold()
            if status in self.settings.aliases["values"]["orders"]["status"]:
                choices.setdefault(status, []).append((other, other_policy))
        accepted = []
        for value, witnesses in sorted(choices.items()):
            independent = {record.source for record, _ in witnesses}
            authorities = {record.source for record, authority in witnesses if column in authority.authoritative_fields}
            contradiction = any(column in witness.authoritative_fields for alternative, records in choices.items()
                                if alternative != value for _, witness in records)
            supported = (bool(authorities) or len(independent) >= 2) and not contradiction
            features = (min(len(independent), 4) / 4, float(bool(authorities)), float(contradiction),
                        float(value == old), float(column in policy.authoritative_fields),
                        *(float(value == item) for item in self.settings.aliases["values"]["orders"]["status"]))
            accepted.append(Choice(value, features, supported, float(supported),
                                   (("independent_witnesses", float(len(independent))),
                                    ("authoritative_witness", bool(authorities)))))
        if not accepted:
            return None
        return Case(row, column, row.values.get(column), "replace", tuple(accepted))
