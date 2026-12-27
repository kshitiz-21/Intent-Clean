"""W6 scores outlet links subject to independent identity bounds."""

from src.workers.base import Case, Choice, Record, SourcePolicy, Worker, same, text_similarity


class OutletWorker(Worker):
    """Link matching outlet IDs in a confirmed shared registry."""

    id = "W6"

    def case(self, row: Record, column: str, policy: SourcePolicy, *,
             peers: tuple[tuple[Record, SourcePolicy], ...] = (), **context: object) -> Case | None:
        if len(peers) != 1 or row.table not in {"listings", "outlets", "orders"}:
            return None
        other, reference_policy = peers[0]
        if other.table not in {"outlets", "listings"} or row.id == other.id:
            return None
        a, b = row.values, other.values
        same_registry = same(policy.outlet_namespace, reference_policy.outlet_namespace)
        id_match = same(a.get("outlet_id", ""), b.get("outlet_id", ""))
        brand_conflict = bool(a.get("brand_id") and b.get("brand_id") and a["brand_id"] != b["brand_id"])
        venue_conflict = bool(a.get("venue_id") and b.get("venue_id") and a["venue_id"] != b["venue_id"])
        safe = bool(same_registry and id_match and not brand_conflict and not venue_conflict)
        similarity = text_similarity(a.get("outlet_name", ""), b.get("outlet_name", ""))
        features = (id_match, same_registry, float(brand_conflict), float(venue_conflict), similarity,
                    text_similarity(a.get("address", ""), b.get("address", "")),
                    same(a.get("pincode", ""), b.get("pincode", "")),
                    same(a.get("city", "").casefold(), b.get("city", "").casefold()))
        return Case(row, "outlet_link", a.get("outlet_link"), "link_outlet", (
            Choice(other.id, features, safe, float(safe), (("reference_row_id", other.id),)),
        ))
