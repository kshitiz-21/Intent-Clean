"""W5 proposes reversible links for supported transaction duplicates."""

from src.profile import decimal_value, iso_value
from src.workers.base import Case, Choice, Record, SourcePolicy, Worker, same, text_similarity


def same_order_scope(left: Record, right: Record) -> bool:
    """Require a stable merchant/outlet/channel namespace for two orders."""

    if left.table != "orders" or right.table != "orders" or left.id == right.id:
        return False
    a, b = left.values, right.values
    return all(same(a.get(key, ""), b.get(key, "")) for key in ("order_namespace", "outlet_id", "channel"))


class DuplicateWorker(Worker):
    """Propose soft duplicate_of metadata after hard cannot-link checks."""

    id = "W5"

    def case(self, row: Record, column: str, policy: SourcePolicy, *,
             peers: tuple[tuple[Record, SourcePolicy], ...] = (), **context: object) -> Case | None:
        if len(peers) != 1 or row.table != "orders" or peers[0][0].table != "orders":
            return None
        other, _ = peers[0]
        a, b = row.values, other.values
        scope = same_order_scope(row, other)
        id_match = same(a.get("external_order_id", ""), b.get("external_order_id", ""))
        date_a, date_b = iso_value(a.get("placed_at", "")), iso_value(b.get("placed_at", ""))
        time_match = date_a is not None and date_a == date_b
        canonical = {alias: target for target, aliases in self.settings.aliases["values"]["orders"]["status"].items()
                     for alias in aliases}
        status_match = same(canonical.get(a.get("status", "").strip().casefold(), ""),
                            canonical.get(b.get("status", "").strip().casefold(), ""))
        amount_a = decimal_value(a.get("gross_amount", ""))
        amount_b = decimal_value(b.get("gross_amount", ""))
        amount_match = amount_a is not None and amount_a == amount_b
        raw_amount_matches = same(a.get("gross_amount", ""), b.get("gross_amount", ""))
        safe = bool(scope and id_match and time_match and status_match and (amount_match or raw_amount_matches))
        options = (Choice(other.id, (float(scope), id_match, float(time_match), status_match,
                                    float(amount_match), raw_amount_matches, float(row.source != other.source),
                                    text_similarity(a.get("external_order_id", ""), b.get("external_order_id", ""))),
                          safe, float(safe), (("candidate_row_id", other.id), ("soft_link", True))),)
        return Case(row, "duplicate_of", a.get("duplicate_of"), "soft_duplicate", options)
