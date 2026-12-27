"""W1 maps source headers through a table-scoped candidate vocabulary."""

from src.ingest import _header_key
from src.workers.base import Case, Choice, Record, SourcePolicy, Worker, shape, text_similarity


class SchemaWorker(Worker):
    """Propose a schema record without renaming the observed column."""

    id = "W1"

    def case(self, row: Record, column: str, policy: SourcePolicy, **context: object) -> Case | None:
        header = row.values.get("header", "")
        vocabulary = self.settings.schema["tables"].get(row.table, {}).get("fields", [])
        if not header or not vocabulary:
            return None
        declared = dict(policy.mappings).get(header)
        aliases = self.settings.aliases["headers"].get(row.table, {})
        normalized = _header_key(header)
        occupied = set(row.values.get("occupied", "").split("|"))
        choices = []
        for field in vocabulary:
            exact = normalized == _header_key(field)
            recognized = any(normalized == _header_key(alias) for alias in aliases.get(field, ()))
            approved = declared == field
            collision = field in occupied and not exact
            # A payout cannot become sales. Financial alias meanings need an explicit definition.
            payout_conflict = ("payout" in normalized or "settlement" in normalized) and field in {"gross_amount", "net_sales"}
            sensitive = field in {"gross_amount", "net_sales", "payout"}
            safe = (not payout_conflict and not collision and (not declared or approved)
                    and (approved or exact or (recognized and not sensitive)))
            header_similarity = text_similarity(normalized, _header_key(field))
            reference_similarity = max((text_similarity(normalized, _header_key(alias))
                                        for alias in aliases.get(field, ())), default=0.0)
            sample = row.values.get("sample", "")
            features = (*shape(header), *shape(sample), header_similarity, reference_similarity,
                        float(exact), float(recognized), float(approved), float(sensitive),
                        float(field.endswith("_id")), float(field.endswith("_amount")), float(collision))
            rule = 1.0 if approved or exact else 0.9 if safe else 0.0
            choices.append(Choice(field, features, safe, rule, (("source_header", header), ("canonical_field", field))))
        # The explicit UNKNOWN alternative is supported for unsupported headers.
        return Case(row, "__schema_mapping__", header, "map_schema", tuple(choices))
