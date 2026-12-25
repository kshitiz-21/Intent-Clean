from pathlib import Path

import yaml

from src.contracts import WORKER_ORDER

CONFIG = Path(__file__).resolve().parents[2] / "config"


def load(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


def test_worker_order_and_training_status():
    registry = load("worker_registry.yaml")
    assert tuple(registry["execution_order"]) == WORKER_ORDER
    assert set(registry["workers"]) == set(WORKER_ORDER)
    assert all(
        entry["status"] == "not_trained" and entry["artifact"] is None
        for entry in registry["workers"].values()
    )


def test_canonical_keys_protection_and_review_policy():
    tables = load("schema.yaml")["tables"]
    for table in tables.values():
        assert set(table["key"]) <= set(table["fields"])
        assert set(table["protected_fields"]) <= set(table["fields"])
    assert tables["order_items"]["key"] == ["order_key", "line_id"]
    assert "gross_amount" in tables["orders"]["protected_fields"]
    assert load("rules.yaml")["verification"]["pending_review_is_blocking"]
    assert load("aliases.yaml")["fields"] == {}
