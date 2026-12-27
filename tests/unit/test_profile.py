"""Exercise aligned profiling and conservative detection on source snapshots."""

from pathlib import Path

from src.detect import Finding, findings, make_issues
from src.profile import Profiler, RawRow, Source, read_sources


def test_blueprint_sample_flags_status_amount_and_ambiguous_dates() -> None:
    path = Path(__file__).resolve().parents[1] / "fixtures" / "pos_mg_road.csv"
    original = path.read_bytes()
    profiler = Profiler()
    source, = read_sources(path)
    profile = profiler.build([source])
    by_order = {row.values["OrderNo"]: row.id for row in source.rows}
    assert profile.alignments[source.key]["Total_Sales"] == "gross_amount"
    assert profile.columns[source.key]["OrderDate"]["parse_rate"] == 2 / 6
    # 04/04/2026 is the same day under both date conventions.
    assert profile.columns[source.key]["OrderNo"]["type"] == "identifier"
    issues = make_issues("fixture", findings(profile.candidates, None, "rules"), profiler.settings)
    assert all(issue.snapshot == "fixture" and issue.evidence["rule_ids"] for issue in issues)
    diagnosed = {issue.code: set(issue.row_ids) for issue in issues}
    assert diagnosed["SEMANTIC_STATUS_TYPO"] == {by_order["P1002"]}
    assert diagnosed["FORMAT_CURRENCY_TEXT"] == {by_order["P1006"]}
    assert by_order["P1001"] in diagnosed["FORMAT_AMBIGUOUS_DATE"]
    assert "DUPLICATE_EXPORT_ROW" not in diagnosed
    assert "FORMAT_INVALID_DATE" not in diagnosed
    assert source.rows[0].values["OrderDate"] == "03/04/2026"
    assert path.read_bytes() == original


def test_profile_cross_source_candidates_and_foreign_keys() -> None:
    registry = Source("registry", "outlets", ("outlet_id", "outlet_name"),
                      (RawRow("outlet", {"outlet_id": "001", "outlet_name": "Blue Olive"}),))
    order = {"order_namespace": "pos:001", "outlet_id": "001", "channel": "pos",
             "external_order_id": "0007", "placed_at": "2026-04-01T12:00:00",
             "status": "delivered", "gross_amount": "200"}
    result = Profiler().build([
        registry,
        Source("A", "orders", tuple(order), (
            RawRow("primary", order),
            RawRow("replay", order),
            RawRow("distinct", {**order, "external_order_id": "0008"}),
        )),
        Source("B", "orders", tuple(order), (RawRow("conflict", {**order, "status": "cancelled"}),)),
        Source("listings", "listings", ("outlet_id", "outlet_name"), (
            RawRow("alias", {"outlet_id": "001", "outlet_name": "Blue Oliive"}),
            RawRow("missing-parent", {"outlet_id": "009", "outlet_name": "Blue Olive"}),
        )),
    ])
    assert result.duplicate_blocks[0]["row_ids"] == ["primary", "replay", "conflict"]
    codes = {(candidate.code, candidate.row_ids) for candidate in result.candidates if candidate.rule_ids}
    assert ("DUPLICATE_EXPORT_ROW", ("primary", "replay")) in codes
    assert ("CONFLICT_ORDER_STATUS", ("conflict", "primary")) in codes
    assert all("distinct" not in ids for code, ids in codes if code == "DUPLICATE_EXPORT_ROW")
    assert ("OUTLET_NAME_ALIAS", ("alias",)) in codes
    assert result.foreign_key_violations == [
        {"reference": "outlets.outlet_id", "reason": "missing_parent", "row_id": "missing-parent"}
    ]


def test_iqr_mad_flags_a_group_anomaly_and_batches_hybrid_evidence() -> None:
    rows = tuple(RawRow(str(index), {
        "outlet_id": "O", "channel": "pos", "currency": "EUR", "gross_amount": str(amount),
        "external_order_id": str(index),
    }) for index, amount in enumerate([100, 101, 99, 100, 99, 101] * 3 + [10000]))
    profiler = Profiler()
    source = Source("orders", "orders", tuple(rows[0].values), rows)
    profile = profiler.build([source])
    flags = [item for item in profile.candidates if item.code == "ANOMALY_AMOUNT_SPIKE" and item.rule_ids]
    flag, = flags
    assert flag.row_ids == ("18",)
    assert flag.evidence["iqr_flag"] and flag.evidence["mad_flag"]
    assert flag.evidence["interpretation"] == "anomaly_flag"
    merged, = make_issues("test", [Finding(flag, True, False, None), Finding(flag, False, True, 0.89)],
                          profiler.settings)
    assert merged.row_ids == ["18"] and len(merged.evidence["observations"]) == 1
    assert merged.evidence["observations"][0]["ml_score"] == 0.89
