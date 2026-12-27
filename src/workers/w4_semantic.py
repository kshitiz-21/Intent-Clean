"""W4 scores approved category candidates and preserves unknown terms."""

from src.workers.base import Case, Choice, Record, SourcePolicy, Worker, shape, text_similarity


class SemanticWorker(Worker):
    """Propose a text correction only from an approved dictionary."""

    id = "W4"

    def case(self, row: Record, column: str, policy: SourcePolicy, **context: object) -> Case | None:
        labels = self.settings.aliases["values"].get(row.table, {}).get(column, {})
        old = row.values.get(column, "")
        normalized = old.strip().casefold()
        if not labels or not normalized:
            return None
        choices = []
        for target, aliases in labels.items():
            approved = normalized in {alias.casefold() for alias in aliases}
            features = (*shape(old), text_similarity(old, target),
                        max(text_similarity(old, alias) for alias in aliases),
                        float(approved), float(normalized == target))
            choices.append(Choice(target, features, approved, float(approved), (("dictionary_field", column),)))
        return Case(row, column, old, "replace", tuple(choices))
