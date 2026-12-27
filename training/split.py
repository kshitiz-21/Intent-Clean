"""Partition clean outlet/source groups before generating any errors."""

from collections.abc import Sequence
from random import Random

from training.generate import Group


def split_groups(groups: Sequence[Group], seed: int) -> dict[str, list[Group]]:
    """Keep group boundaries, business entities, and labeled pairs intact."""

    if len(groups) < 5 or len(groups) % 5:
        raise ValueError("Exact 60/20/20 requires a positive multiple of five groups")
    owners: dict[tuple[str, str], str] = {}
    row_ids: set[str] = set()
    group_ids = {group.id for group in groups}
    if len(group_ids) != len(groups):
        raise ValueError("Group identifiers must be unique")
    for group in groups:
        local_ids = set()
        for (source, _), rows in group.files.items():
            for row in rows:
                if row["source_id"] != source or row["row_id"] in row_ids:
                    raise ValueError("Inconsistent source or repeated row ID")
                row_ids.add(row["row_id"])
                local_ids.add(row["row_id"])
                for field in ("brand_id", "venue_id", "outlet_id", "order_key", "source_id"):
                    if value := row.get(field):
                        owner = owners.setdefault((field, value), group.id)
                        if owner != group.id:
                            raise ValueError(f"{field} {value!r} spans groups")
        for labels in group.labels.values():
            for label in labels:
                if not local_ids.issuperset(label["row_ids"]):
                    raise ValueError("A labeled pair or record spans groups")

    shuffled = sorted(groups, key=lambda group: group.id)
    Random(seed).shuffle(shuffled)
    fifth = len(shuffled) // 5
    return {
        "train": shuffled[:3 * fifth],
        "validation": shuffled[3 * fifth:4 * fifth],
        "test": shuffled[4 * fifth:],
    }
