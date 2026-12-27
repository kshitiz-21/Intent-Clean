"""Verify worker proposals against immutable snapshots and hard safety rules."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.contracts import Issue, Patch, Task
from src.detect import findings, make_issues
from src.profile import Profiler, Settings, read_sources
from src.workers import ReadOnlySnapshot, Record, SourcePolicy, prepare_snapshot
from src.workers.base import FrozenModel
from src.workers.w1_schema import SchemaWorker
from src.workers.w2_format import FormatWorker
from src.workers.w3_missing import MissingWorker
from src.workers.w4_semantic import SemanticWorker
from src.workers.w5_duplicates import DuplicateWorker
from src.workers.w6_outlet import OutletWorker
from src.workers.w7_anomaly import AnomalyWorker
from src.workers.w8_conflict import ConflictWorker


def _task(worker, issue_ids: list[str]) -> Task:
    return Task(task_id=worker.id, issue_ids=issue_ids, worker_id=worker.id, snapshot="snapshot", depends_on=[])


def _issue(code: str, ids: list[str], column: str, *, table: str = "orders",
           evidence: dict | None = None) -> Issue:
    return Issue(id=code, snapshot="snapshot", code=code, table=table,
                 row_ids=ids, column=column, evidence=evidence or {}, score=1.0)


def test_fixture_workers_preserve_the_raw_file_and_protected_fields() -> None:
    path = Path(__file__).resolve().parents[1] / "fixtures" / "pos_mg_road.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    profiler = Profiler()
    source, = read_sources(path)
    by_order = {row.values["OrderNo"]: row.id for row in source.rows}
    issues = make_issues("snapshot", findings(profiler.build([source]).candidates, None, "rules"), profiler.settings)
    duplicate = _issue("DUPLICATE_EXPORT_ROW", [by_order["P1001"], by_order["P1004"]], "external_order_id")
    issues.append(duplicate)
    snapshot = prepare_snapshot("snapshot", [source], issues)
    format_worker = FormatWorker(profiler.settings)
    format_patches = format_worker.predict(_task(format_worker, [issue.id for issue in issues]), snapshot)
    patch, = format_patches
    assert patch.field == "gross_amount_typed" and patch.proposed == "600"
    assert patch.row_id == by_order["P1006"]
    assert snapshot.records[by_order["P1001"]].values["placed_at"] == "03/04/2026"
    assert snapshot.records[by_order["P1006"]].values["gross_amount"] == "INR 600"
    status_worker = SemanticWorker(profiler.settings)
    status, = status_worker.predict(_task(status_worker, [issue.id for issue in issues]), snapshot)
    assert status.proposed == "delivered" and status.row_id == by_order["P1002"]
    duplicate_worker = DuplicateWorker(profiler.settings)
    assert duplicate_worker.predict(_task(duplicate_worker, [duplicate.id]), snapshot) == []
    schema = SchemaWorker(profiler.settings)
    mappings = schema.predict(_task(schema, [issue.id for issue in issues]), snapshot)
    assert {item.proposed for item in mappings} == {"external_order_id", "placed_at"}
    protected = profiler.settings.schema["tables"]["orders"]["protected_fields"]
    for candidate in [*format_patches, status, *mappings]:
        assert candidate.field not in protected
        assert Patch.model_validate(candidate.model_dump()) == candidate
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with pytest.raises(TypeError):
        snapshot.records[status.row_id].values["status"] = "modified"


def test_w3_proposes_an_estimate_without_filling_the_observation() -> None:
    settings = Settings.load()
    row = Record("r", "orders", "source", {
        "outlet_id": "001", "channel": "pos", "status": "delivered",
        "delivery_minutes": "", "placed_at": "2026-04-04T12:00:00",
    })
    issue = _issue("MISSING_DELIVERY_MINUTES", ["r"], "delivery_minutes")
    snapshot = ReadOnlySnapshot("snapshot", {"r": row}, (issue,))
    model = Pipeline([("scale", StandardScaler()), ("model", DummyRegressor(strategy="constant", constant=37))])
    model.fit(np.zeros((2, 7)), np.array([35, 39]))
    worker = MissingWorker(settings, FrozenModel("regression", model), threshold=18, status="estimate_only")
    patch, = worker.predict(_task(worker, [issue.id]), snapshot)
    assert patch.field == "delivery_minutes_estimated" and patch.proposed == 37
    assert patch.evidence["residual_p90_minutes"] == 18 and patch.old is None
    assert row.values["delivery_minutes"] == ""


def test_w6_cannot_link_distinct_brands_and_w8_keeps_status_history() -> None:
    settings = Settings.load()
    listing = Record("left", "listings", "listing", {"outlet_id": "1", "brand_id": "A", "outlet_name": "Blue"})
    outlet = Record("right", "outlets", "registry", {"outlet_id": "1", "brand_id": "B", "outlet_name": "Blue"})
    issue = _issue("OUTLET_NAME_ALIAS", ["left", "right"], "outlet_name", table="listings")
    snapshot = ReadOnlySnapshot("snapshot", {"left": listing, "right": outlet}, (issue,), {
        "listing": SourcePolicy(outlet_namespace="local"),
        "registry": SourcePolicy(outlet_namespace="local"),
    })
    worker = OutletWorker(settings)
    assert worker.predict(_task(worker, [issue.id]), snapshot) == []
    values = {"order_namespace": "pos:1", "external_order_id": "1", "outlet_id": "1", "channel": "pos"}
    first = Record("current", "orders", "A", {**values, "status": "delivered", "placed_at": "2026-04-01T12:00:00"})
    second = Record("history", "orders", "B", {**values, "status": "cancelled", "placed_at": "2026-04-01T12:01:00"})
    conflict = _issue("CONFLICT_ORDER_STATUS", ["current", "history"], "status")
    history = ReadOnlySnapshot("snapshot", {"current": first, "history": second}, (conflict,),
                               {"B": SourcePolicy(authoritative_fields=("status",))})
    resolver = ConflictWorker(settings)
    assert resolver.predict(_task(resolver, [conflict.id]), history) == []


def test_w7_has_only_a_flag_and_authorized_scaling_is_a_shadow() -> None:
    settings = Settings.load()
    row = Record("r", "orders", "a", {"gross_amount": "1900"})
    issue = _issue("ANOMALY_AMOUNT_SPIKE", ["r"], "gross_amount",
                   evidence={"n": 80, "median": 100, "iqr": 30, "mad": 10, "iqr_flag": True, "mad_flag": True})
    worker = AnomalyWorker(settings)
    flag, = worker.predict(_task(worker, [issue.id]), ReadOnlySnapshot("snapshot", {"r": row}, (issue,)))
    assert flag.action == "flag_anomaly" and flag.field == "__anomaly_flag__" and flag.proposed is True
    assert row.values["gross_amount"] == "1900"
    listing = Record("rating", "listings", "a", {"rating": "8/10"})
    scale_issue = _issue("FORMAT_INVALID_NUMBER", ["rating"], "rating", table="listings")
    formatter = FormatWorker(settings)
    task = _task(formatter, [scale_issue.id])
    assert formatter.predict(task, ReadOnlySnapshot("snapshot", {"rating": listing}, (scale_issue,))) == []
    updated, = formatter.predict(task, ReadOnlySnapshot("snapshot", {"rating": listing}, (scale_issue,),
                                                         {"a": SourcePolicy(rating_scales=(10, 5))}))
    assert updated.field == "rating_typed" and updated.proposed == "4"


def test_local_timestamp_requires_locale_when_ambiguous_and_preserves_minute_precision() -> None:
    formatter = FormatWorker(Settings.load())
    receipt = Record("r", "orders", "bakery", {"placed_at": "03-04-2017 08:30"})
    assert formatter.case(receipt, "placed_at", SourcePolicy()) is None
    case = formatter.case(receipt, "placed_at", SourcePolicy(date_order="dmy"))
    safe, = [item.value for item in case.choices if item.safe]
    assert safe == "2017-04-03T08:30"
