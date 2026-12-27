"""Verify independent gates, review decisions and immutable publication."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import sqlite3

import pyarrow.parquet as pq
import pytest

from src.contracts import Patch
from src.integrate import CandidateSnapshot, CandidateStore
from src.loop import _source_intake, pipeline, run_loop
from src.orchestrate import patch_signature
from src.profile import Settings
from src.review import Decision
from src.store import publish
from src.verify import verify

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pos_mg_road.csv"


@pytest.fixture
def clean(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text("external_order_id,order_key,outlet_id,channel,placed_at,status,gross_amount,currency\n"
                    "0007,K7,shop,web,2026-04-03,delivered,600,INR\n"
                    "0008,K8,shop,web,2026-04-03,delivered,600,INR\n", encoding="utf-8")
    return path


def _alter(candidate, key, **values):
    row = candidate.records[key]
    changed = replace(row, values={**row.values, **values})
    return CandidateSnapshot({**candidate.records, key: changed}, candidate.annotations, candidate.policies,
                             candidate.source_hashes)


@pytest.mark.parametrize("failing_gate", ["raw_sha256", "row_accounting", "protected_fields",
                                          "grain_outlet_integrity", "financial_residual"])
def test_each_hard_gate_can_fail(clean, failing_gate, tmp_path):
    intake, _, _ = _source_intake([clean], Settings.load(), None, False)
    baseline = intake.original
    candidate = baseline
    row = next(iter(intake.parsed_ids))
    assert verify(intake, candidate).committable
    if failing_gate == "raw_sha256":
        clean.write_bytes(clean.read_bytes() + b"\n")
    elif failing_gate == "row_accounting":
        intake = replace(intake, n_input=intake.n_input + 1)
    elif failing_gate == "protected_fields":
        candidate = _alter(candidate, row, external_order_id="different")
    elif failing_gate == "grain_outlet_integrity":
        other = next(key for key in intake.parsed_ids if key != row)
        candidate = replace(candidate, annotations={row: {"duplicate_of": other}})
    else:
        candidate = _alter(candidate, row, gross_amount="602")
    outcome = verify(intake, candidate)
    assert failing_gate in outcome.quality.hard_failures
    assert outcome.quality.status == "REJECTED"
    assert not outcome.committable
    assert outcome.quality.score >= .95
    with pytest.raises(ValueError, match="verified snapshot"):
        publish(tmp_path / "refused", candidate, outcome, intake)
    assert not (tmp_path / "refused").exists()


def test_high_q_shadow_patch_rejected_independently(clean):
    from src.integrate import AuditEntry

    intake, _, _ = _source_intake([clean], Settings.load(), None, False)
    baseline = intake.original
    row = next(iter(intake.parsed_ids))
    candidate = replace(baseline, annotations={row: {"gross_amount_typed": "660"}})
    applied = AuditEntry("job", "bad", baseline.id, candidate.id, "p", row, "gross_amount_typed",
                         "W2", "buggy", 1.0, "typed_shadow", None, None, "660", "660",
                         {"source_field": "gross_amount"}, "applied", "accepted_for_staging")
    output = verify(intake, candidate, audit=(applied,))
    assert output.quality.score >= .95
    assert set(output.quality.hard_failures) == {"protected_fields", "financial_residual"}


def test_exact_rollback_and_failed_signature_are_used(tmp_path):
    intake, _, _ = _source_intake([FIXTURE], Settings.load(), None, False)
    baseline = intake.original
    row = next(iter(intake.parsed_ids))
    other = next(key for key in intake.parsed_ids if key != row)
    observed = []
    with CandidateStore(tmp_path / "candidate.sqlite") as store:
        base_payload = baseline.payload()

        def step(base, iteration, failed):
            observed.append((base.id, failed))
            patch = Patch(patch_id="bug", snapshot=base.id, worker_id="W5", model_version="buggy",
                          row_id=row, field="duplicate_of", old=None, proposed=other, confidence=1.0,
                          evidence={}, action="soft_duplicate")
            # Fault injection at the writer boundary simulates a persisted buggy implementation.
            if iteration == 1:
                from src.integrate import AuditEntry, _json
                from dataclasses import asdict

                candidate = replace(base, annotations={row: {"duplicate_of": other}})
                logged = AuditEntry("job", "fault", base.id, candidate.id, "bug", row, "duplicate_of",
                                    "W5", "buggy", 1.0, "soft_duplicate", None, None, other, other, {},
                                    "applied", "fault_injection")
                with store._transaction():
                    store._save(candidate)
                    store.connection.execute("INSERT INTO candidate_stages VALUES (?, ?, ?, ?)",
                                             ("job", "fault", "test", candidate.id))
                    store.connection.execute("INSERT INTO patch_audit(job_id,stage_id,patch_id,entry) VALUES(?,?,?,?)",
                                             ("job", "fault", "bug", _json(asdict(logged))))
                    store.connection.execute("UPDATE candidate_jobs SET head=? WHERE job_id='job'", (candidate.id,))
                return candidate
            assert patch_signature(patch) in failed
            return base

        result = run_loop(store, "job", intake, lambda _: [], step)
        assert result.snapshot.id == baseline.id
        assert result.snapshot.payload() == base_payload
        assert len(observed) == 2
        assert result.history[0]["status"] == "rolled_back"
        assert result.audit[0] not in result.active
        assert store.connection.execute("SELECT head FROM candidate_jobs").fetchone()[0] == baseline.id


def test_loop_maximum_five_even_with_progress(clean, tmp_path):
    from src.contracts import Issue

    intake, _, _ = _source_intake([clean], Settings.load(), None, False)
    counter = 0
    with CandidateStore(tmp_path / "verify.sqlite") as store:
        def profile(snapshot):
            return [Issue(id=str(index), snapshot=snapshot.id, code="FORMAT_AMBIGUOUS_DATE",
                          table="orders", row_ids=[], column="placed_at", evidence={}, score=1.)
                    for index in range(10 - counter)]

        def step(base, iteration, failed):
            nonlocal counter
            counter += 1
            return base

        result = run_loop(store, "job", intake, profile, step)
    assert counter == len(result.history) == 5
    assert result.after.quality.status == "PARTIAL"


def test_sample_is_partial_and_exports_reconciled_audit(tmp_path):
    before = sha256(FIXTURE.read_bytes()).hexdigest()
    output = tmp_path / "sample"
    result = pipeline([FIXTURE], output)
    assert sha256(FIXTURE.read_bytes()).hexdigest() == before
    assert result.after.quality.status == "PARTIAL"
    assert all(gate.passed for gate in result.after.gates.values())
    assert len(result.history) <= 5
    assert {i.code for i in result.after.issues} == {"FORMAT_AMBIGUOUS_DATE", "SCHEMA_HEADER_ALIAS"}
    records = {row.values["external_order_id"]: row.id for row in result.snapshot.records.values()
               if row.source_row is not None}
    assert records["P1001"] != records["P1004"]
    assert all("duplicate_of" not in result.snapshot.annotations.get(records[key], {})
               for key in ("P1001", "P1004"))
    report = json.loads((output / "report.json").read_text())
    accounting = report["4_patch_accounting"]
    assert accounting["proposed"] == sum(accounting[status] for status in ("applied", "review", "rejected")) == 4
    assert len(report) == 8
    assert not (output / "master").exists()


def test_review_edit_approve_and_reject_go_through_writer(tmp_path):
    original = pipeline([FIXTURE], tmp_path / "open")
    dates = [item for item in original.queue if item.code == "FORMAT_AMBIGUOUS_DATE"]
    mapping = next(item for item in original.queue if item.code == "SCHEMA_HEADER_ALIAS")
    decisions = {
        dates[0].id: Decision(dates[0].id, "edit", "2026-04-03" if dates[0].observed == "03/04/2026" else "2026-04-05"),
        dates[1].id: Decision(dates[1].id, "edit", "2026-01-01"),
        dates[2].id: Decision(dates[2].id, "reject"),
        mapping.id: Decision(mapping.id, "approve"),
    }
    result = pipeline([FIXTURE], tmp_path / "reviewed", decisions=decisions)
    receipts = {entry.evidence["review_id"]: entry for entry in result.audit if "review_id" in entry.evidence}
    assert receipts[dates[0].id].status == "applied"
    assert receipts[dates[1].id].status == "review"
    assert receipts[dates[2].id].status == "rejected"
    assert receipts[mapping.id].status == "applied"
    assert result.snapshot.records[dates[0].row_id].values["placed_at"] == dates[0].observed
    assert result.after.quality.status == "PARTIAL"
    assert result.after.quality.gates_passed


def test_master_has_matching_parquet_and_immutable_sqlite(clean, tmp_path):
    output = tmp_path / "verified"
    result = pipeline([clean], output)
    assert result.after.committable
    assert result.after.quality.status == "VERIFIED"
    version = output / "master" / "versions" / result.snapshot.id
    parquet = pq.read_table(version / "orders.parquet")
    assert sorted(parquet.column("external_order_id").to_pylist()) == ["0007", "0008"]
    intake, _, _ = _source_intake([clean], Settings.load(), None, False)
    assert publish(output / "master", result.snapshot, result.after, intake) == version
    with sqlite3.connect(output / "master" / "master.sqlite") as connection:
        assert connection.execute("SELECT count(*) FROM master_rows").fetchone()[0] == parquet.num_rows
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM master_rows")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("INSERT INTO master_rows VALUES (?, 'orders', 'fake', '{}')", (result.snapshot.id,))


def test_explicit_date_edits_can_finish_sample_without_replacing_source(tmp_path):
    first = pipeline([FIXTURE], tmp_path / "first")
    dates = {"03/04/2026": "2026-04-03", "05/04/2026": "2026-04-05"}
    decisions = {item.id: (Decision(item.id, "edit", dates[item.observed]) if item.code == "FORMAT_AMBIGUOUS_DATE"
                           else Decision(item.id, "approve")) for item in first.queue}
    result = pipeline([FIXTURE], tmp_path / "second", decisions=decisions)
    assert result.after.quality.status == "VERIFIED"
    assert result.after.quality.remaining_issues == []
    assert result.after.quality.score == 1
    raw = {row.values.get("placed_at") for row in result.snapshot.records.values()}
    assert dates.keys() <= raw


def test_declared_item_ledger_has_independent_financial_gate(clean, tmp_path):
    lines = tmp_path / "items.csv"
    lines.write_text("order_key,line_id,item_name,quantity,unit_price,line_total,currency\n"
                     "K7,1,Tea,3,200,600,INR\n"
                     "K8,1,Tea,1,500,500,INR\n", encoding="utf-8")
    result = pipeline([clean, lines], tmp_path / "strict", complete_item_ledger=True)
    assert result.after.quality.hard_failures == ["financial_residual"]
    assert result.after.quality.status == "REJECTED"


def test_verified_duplicate_is_soft_and_financially_explained(tmp_path):
    path = tmp_path / "repeat.csv"
    path.write_text("external_order_id,order_namespace,outlet_id,channel,placed_at,status,gross_amount\n"
                    "0007,registry,shop,web,2026-04-03,delivered,600\n"
                    "0007,registry,shop,web,2026-04-03,delivered,600\n", encoding="utf-8")
    result = pipeline([path], tmp_path / "repeat-run")
    assert result.before.quality.metrics["U"] == .5
    assert result.after.quality.metrics["U"] == 1
    assert result.after.quality.status == "VERIFIED"
    assert set(result.after.row_dispositions.values()) == {"kept", "excluded"}
    entry, = result.after.reconciliation
    assert (entry["baseline"], entry["candidate"], entry["explained_corrections"], entry["residual"]) == (
        "1200", "600", "-600", "0",
    )
    assert len([record for record in result.snapshot.records.values() if record.source_row is not None]) == 2


def test_xlsx_formula_is_never_evaluated_and_blocks_master(tmp_path):
    from openpyxl import Workbook

    source = tmp_path / "orders.xlsx"
    workbook = Workbook()
    workbook.active.append(["external_order_id", "placed_at", "status", "gross_amount"])
    workbook.active.append(["0001", "2026-04-03", "delivered", "=300+300"])
    workbook.save(source)
    digest = sha256(source.read_bytes()).hexdigest()
    result = pipeline([source], tmp_path / "xlsx")
    assert sha256(source.read_bytes()).hexdigest() == digest
    assert result.after.quality.status == "PARTIAL"
    assert any(issue.startswith("formula:") for issue in result.after.quality.remaining_issues)
    row, = [row for row in result.snapshot.records.values() if row.source_row is not None]
    assert row.values == {"external_order_id": "0001", "placed_at": "2026-04-03", "status": "delivered"}
    assert not (tmp_path / "xlsx" / "master").exists()


def test_three_keyed_replays_share_one_parent_for_items_and_settlements(tmp_path):
    orders = tmp_path / "orders.csv"
    orders.write_text(
        "order_key,order_namespace,external_order_id,outlet_id,channel,placed_at,status,currency,gross_amount\n"
        + "K,registry,0010,shop,web,2026-04-03,delivered,INR,600\n" * 3, encoding="utf-8")
    items = tmp_path / "items.csv"
    items.write_text("order_key,line_id,item_name,quantity,unit_price,line_total\nK,01,Tea,2,300,600\n",
                     encoding="utf-8")
    settlements = tmp_path / "payout.csv"
    settlements.write_text("channel,settlement_id,payout,order_key\nweb,S1,500,K\n", encoding="utf-8")
    result = pipeline([orders, items, settlements], tmp_path / "canonical", settlement_grain="payout")
    assert result.after.quality.status == "VERIFIED"
    links = [metadata["duplicate_of"] for metadata in result.snapshot.annotations.values() if "duplicate_of" in metadata]
    assert len(links) == 2
    assert len(set(links)) == 1
    assert list(result.after.row_dispositions.values()).count("excluded") == 2
    assert all(row.values.get("order_key") == "K" for row in result.snapshot.records.values()
               if row.source_row is not None)
    gross = next(item for item in result.after.reconciliation if item["field"] == "gross_amount")
    assert float(gross["explained_corrections"]) == -1200
    assert float(gross["residual"]) == 0


@pytest.mark.parametrize("variant", [
    "K,other,0010,shop,web,2026-04-03,delivered,INR,600",
    "K,registry,0010,shop,web,2026-04-03,cancelled,INR,600",
    "K,registry,0010,shop,web,2026-04-03,delivered,INR,1250",
    "K,registry,0010,shop,web,2026-05-03,delivered,INR,600",
])
def test_reused_key_with_conflicting_evidence_cannot_be_canonicalized(tmp_path, variant):
    orders = tmp_path / "orders.csv"
    orders.write_text("order_key,order_namespace,external_order_id,outlet_id,channel,placed_at,status,currency,gross_amount\n"
                      "K,registry,0010,shop,web,2026-04-03,delivered,INR,600\n"
                      + variant + "\n", encoding="utf-8")
    items = tmp_path / "items.csv"
    items.write_text("order_key,line_id,item_name\nK,01,Tea\n", encoding="utf-8")
    result = pipeline([orders, items], tmp_path / "conflict")
    assert result.after.quality.status == "REJECTED"
    assert result.after.quality.hard_failures == ["grain_outlet_integrity"]
    assert any(error[-1] == "ambiguous_foreign_key" for error in
               result.after.gates["grain_outlet_integrity"].evidence["errors"])
    assert not any("duplicate_of" in values for values in result.snapshot.annotations.values())


def test_exact_same_source_replay_keeps_ambiguous_date_open(tmp_path):
    from src.orchestrate import orchestrate

    orders = tmp_path / "orders.csv"
    orders.write_text("order_key,order_namespace,external_order_id,outlet_id,channel,placed_at,status,gross_amount\n"
                      + "K,registry,0010,shop,web,03/04/2026,delivered,600\n" * 2, encoding="utf-8")
    settings = Settings.load()
    intake, sources, _ = _source_intake([orders.resolve()], settings, None, False)
    with CandidateStore(tmp_path / "candidate.sqlite", settings) as store:
        result = orchestrate(sources, store, "orders")
    assert any("duplicate_of" in values for values in result.candidate.annotations.values())
    assert not any("placed_at_typed" in values for values in result.candidate.annotations.values())
    assert {row.values["placed_at"] for row in result.candidate.records.values() if row.source_row} == {"03/04/2026"}
    assert verify(intake, result.candidate, audit=result.audit).quality.status == "PARTIAL"


@pytest.mark.parametrize("first_duration,second_duration,expect_link", [("", "35", True), ("30", "35", False)])
def test_keyed_replays_preserve_observed_delivery_duration(tmp_path, first_duration, second_duration, expect_link):
    path = tmp_path / "orders.csv"
    prefix = "K,registry,0010,shop,web,2026-04-03,delivered,600,"
    path.write_text("order_key,order_namespace,external_order_id,outlet_id,channel,placed_at,status,gross_amount,"
                    "delivery_minutes\n" + prefix + first_duration + "\n" + prefix + second_duration + "\n",
                    encoding="utf-8")
    items = tmp_path / "items.csv"
    items.write_text("order_key,line_id,item_name\nK,01,Tea\n", encoding="utf-8")
    result = pipeline([path, items], tmp_path / "duration")
    links = [other for meta in result.snapshot.annotations.values() if (other := meta.get("duplicate_of"))]
    if expect_link:
        assert len(links) == 1
        assert result.snapshot.records[links[0]].values["delivery_minutes"] == "35"
        assert result.after.quality.gates_passed
    else:
        assert not links
        assert result.after.quality.hard_failures == ["grain_outlet_integrity"]


@pytest.mark.parametrize("declare,price,line_total,expected", [
    (True, "300", "600", "VERIFIED"),
    (False, "300", "600", "REJECTED"),
    (True, "299", "600", "REJECTED"),
])
def test_only_complete_trusted_lines_can_resolve_observed_gross_versions(tmp_path, declare, price, line_total, expected):
    from src.workers import SourcePolicy

    orders = tmp_path / "orders.csv"
    orders.write_text(
        "order_key,order_namespace,external_order_id,outlet_id,channel,placed_at,status,currency,gross_amount\n"
        "K,ns,20,shop,web,2026-04-03,delivered,INR,900\n"
        "K,ns,20,shop,web,2026-04-03,delivered,INR,600\n", encoding="utf-8")
    items = tmp_path / "items.csv"
    items.write_text("order_key,line_id,item_name,quantity,unit_price,line_total\n"
                     f"K,1,Tea,2,{price},{line_total}\n", encoding="utf-8")
    policy = SourcePolicy(currency="INR", authoritative_fields=("line_total",) if declare else ())
    result = pipeline([orders, items], tmp_path / "ledger-version", policies={str(items): policy})
    assert result.after.quality.status == expected
    assert all(row.values["gross_amount"] in {"600", "900"} for row in result.snapshot.records.values()
               if row.table == "orders" and row.source_row is not None)
    if expected == "VERIFIED":
        excluded, = [row for row, alignment in result.after.row_dispositions.items() if alignment == "excluded"]
        assert result.snapshot.records[excluded].values["gross_amount"] == "900"
        assert result.snapshot.records[result.snapshot.annotations[excluded]["duplicate_of"]].values["gross_amount"] == "600"
        assert any(entry.evidence.get("proof") == "authoritative_item_ledger" for entry in result.active)
    else:
        assert not any("duplicate_of" in values for values in result.snapshot.annotations.values())
        reviews = [item for item in result.queue if item.reason == "unresolved_order_versions"]
        assert reviews
        assert all(item.suggested is None for item in reviews)


def test_ledger_mismatch_without_matching_observed_version_requires_review(tmp_path):
    from src.workers import SourcePolicy

    orders = tmp_path / "orders.csv"
    orders.write_text("order_key,external_order_id,placed_at,status,currency,gross_amount\n"
                      "K,20,2026-04-03,delivered,INR,900\n", encoding="utf-8")
    items = tmp_path / "items.csv"
    items.write_text("order_key,line_id,item_name,quantity,unit_price,line_total\n"
                     "K,1,Tea,2,300,600\n", encoding="utf-8")
    result = pipeline([orders, items], tmp_path / "unwitnessed",
                      policies={str(items): SourcePolicy(currency="INR", authoritative_fields=("line_total",))})
    assert result.after.quality.gates_passed
    assert result.after.quality.status == "PARTIAL"
    review, = [entry for entry in result.queue if entry.reason == "authoritative_ledger_mismatch"]
    assert review.suggested is None
    assert review.evidence["confirmed_line_gross"] == {"currency": "INR", "amount": "600"}
    assert not (tmp_path / "unwitnessed" / "master").exists()


def test_declared_status_authority_does_not_allow_conflicting_authoritative_sources(tmp_path):
    from src.workers import SourcePolicy

    primary, secondary = (tmp_path / name for name in ("primary.csv", "secondary.csv"))
    header = "order_key,order_namespace,external_order_id,outlet_id,channel,placed_at,status,gross_amount\n"
    primary.write_text(header + "K,ns,20,shop,web,2026-04-03,delivered,600\n", encoding="utf-8")
    secondary.write_text(header + "K,ns,20,shop,web,2026-04-03,cancelled,600\n", encoding="utf-8")
    authority = SourcePolicy(authoritative_fields=("status",))
    resolved = pipeline([primary, secondary], tmp_path / "resolved-status", policies={str(primary): authority})
    assert resolved.after.quality.status == "VERIFIED"
    assert any(entry.worker_id == "W8" and entry.after == "delivered" for entry in resolved.active)
    unresolved = pipeline([primary, secondary], tmp_path / "unresolved-status",
                          policies={str(primary): authority, str(secondary): authority})
    assert unresolved.after.quality.status == "REJECTED"
    assert any(entry.reason == "unresolved_order_versions" for entry in unresolved.queue)
