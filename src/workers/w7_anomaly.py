"""W7 emits anomaly flags and never proposes an observed-value change."""

import math

from src.profile import decimal_value
from src.workers.base import Case, Choice, Record, SourcePolicy, Worker


class AnomalyWorker(Worker):
    """Score an observed amount against comparable cohort context."""

    id = "W7"
    kind = "anomaly"

    def case(self, row: Record, column: str, policy: SourcePolicy, *,
             details: dict[str, object] | None = None, **context: object) -> Case | None:
        amount = decimal_value(row.values.get(column, ""))
        if row.table != "orders" or column != "gross_amount" or amount is None or not details:
            return None
        if not all(isinstance(details.get(key), (int, float)) for key in ("n", "median", "iqr", "mad")):
            return None
        n, median, iqr, mad = (float(details[key]) for key in ("n", "median", "iqr", "mad"))
        minimum = self.settings.rules["outliers"]["min_group_size"]
        if n < minimum or not all(math.isfinite(value) for value in (n, median, iqr, mad)) or max(iqr, mad) <= 0:
            return None
        difference = amount - median
        features = (math.asinh(difference / max(1.0, iqr)), math.asinh(difference / max(1.0, mad)),
                    math.log1p(max(0.0, amount)) - math.log1p(max(0.0, median)),
                    math.log1p(max(0.0, iqr)) - math.log1p(max(0.0, abs(median))))
        iqr_hit, mad_hit = bool(details.get("iqr_flag")), bool(details.get("mad_flag"))
        rule = float((iqr_hit and mad_hit) if iqr and mad else (iqr_hit or mad_hit))
        return Case(row, "__anomaly_flag__", None, "flag_anomaly", (
            Choice(True, features, True, rule, (("source_field", column), ("review_required", True))),
        ))
