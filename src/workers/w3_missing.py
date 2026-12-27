"""W3 estimates delivery duration using non-target context only."""

from src.profile import iso_value
from src.workers.base import Case, Choice, Record, SourcePolicy, Worker


class MissingWorker(Worker):
    """Propose a separate duration estimate with an uncertainty interval."""

    id = "W3"
    kind = "regression"

    def case(self, row: Record, column: str, policy: SourcePolicy, **context: object) -> Case | None:
        if (row.table != "orders" or column != "delivery_minutes"
            or row.values.get(column, "").strip().casefold() not in {"", "?", "null", "unknown", "none"}
            or row.values.get("status", "").casefold() not in {"delivered", "refunded", "partially_refunded"}):
            return None
        channel = row.values.get("channel", "")
        placed = iso_value(row.values.get("placed_at", ""))
        if not channel or not row.values.get("outlet_id") or placed is None:
            return None
        hour = getattr(placed, "hour", 12)
        features = (placed.weekday() / 6, hour / 23, float(hour in range(11, 15)),
                    *(float(channel == value) for value in ("pos", "swiggy", "zomato")),
                    float(row.values["status"].casefold() == "delivered"))
        return Case(row, "delivery_minutes_estimated", row.values.get("delivery_minutes_estimated"),
                    "estimate", (Choice(True, features),))
