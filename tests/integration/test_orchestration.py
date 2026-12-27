"""Exercise Phase 4 candidate transactions and reconciled patch auditing."""

import hashlib
from pathlib import Path
import sqlite3

import pytest

from src.contracts import Patch
from src.integrate import CandidateSnapshot, CandidateStore, integrate_patches
from src.orchestrate import orchestrate
from src.profile import Settings, read_sources
from src.workers import Record, SourcePolicy


def _order(identifier: str, status: str, *, external: str = "0001", source: str = "pos") -> Record:
    return Record(identifier, "orders", source, {
        "status": status, "gross_amount": "100", "order_namespace": "pos:shop", "outlet_id": "shop",
        "channel": "pos", "external_order_id": external, "placed_at": "2026-04-01T12:30",
    })


def _patch(candidate: CandidateSnapshot, identifier: str, *, old="delivrd", proposed="delivered",
           row="a", field="status", worker="W4", action="replace", evidence=None, snapshot=None) -> Patch:
    return Patch(patch_id=identifier, snapshot=snapshot or candidate.id, worker_id=worker,
                 model_version="rules", row_id=row, field=field, old=old, proposed=proposed,
                 confidence=1.0, evidence=evidence or {}, action=action)


def test_demo_stages_and_retries_without_touching_uploaded_bytes(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "fixtures" / "pos_mg_road.csv"
    raw = hashlib.sha256(path.read_bytes()).hexdigest()
    source, = read_sources(path)
    rows = {row.values["OrderNo"]: row.id for row in source.rows}
    with CandidateStore(tmp_path / "demo.sqlite") as store:
        result = orchestrate([source], store, "example")
        retried = orchestrate([source], store, "example")
        assert result.audit == retried.audit and result.candidate.id == retried.candidate.id
        assert result.counts == {"proposed": 4, "applied": 4, "review": 0, "rejected": 0}
        assert len(store.audit("example")) == 4
    assert [task.worker_id for task in result.tasks] == ["W1", "W2", "W4"]
    assert result.tasks[1].depends_on == [result.tasks[0].task_id]
    assert result.tasks[1].snapshot != result.tasks[0].snapshot
    assert result.candidate.records[rows["P1002"]].values["status"] == "delivered"
    assert result.candidate.annotations[rows["P1006"]]["gross_amount_typed"] == "600"
    assert result.candidate.records[rows["P1006"]].values["gross_amount"] == "INR 600"
    assert result.candidate.records[rows["P1001"]].values["placed_at"] == "03/04/2026"
    assert result.candidate.source_hashes[source.key] == raw
    assert sum(row.source_row is not None for row in result.candidate.records.values()) == 6
    assert not any(p.field == "duplicate_of" for p in result.audit)
    assert "FORMAT_AMBIGUOUS_DATE" in {item.issue.code for item in result.unresolved}
    assert hashlib.sha256(path.read_bytes()).hexdigest() == raw


def test_integrator_rejects_stale_protected_and_forged_typed_proposals() -> None:
    candidate = CandidateSnapshot({"a": _order("a", "delivrd")})
    intents = [
        _patch(candidate, "stale", snapshot="stale-sha"),
        _patch(candidate, "protected", field="gross_amount", old="100", proposed="0"),
        _patch(candidate, "wrong-old", old="Delivered"),
        _patch(candidate, "wrong-type", field="gross_amount_typed", old=None, proposed="200",
               worker="W2", action="typed_shadow", evidence={"source_field": "gross_amount"}),
    ]
    results = integrate_patches(candidate, intents, job_id="j", stage_id="s", settings=Settings.load())
    assert [entry.reason for entry in results.audit] == [
        "stale_snapshot", "protected_field", "old_value_mismatch", "typed_value_not_supported",
    ]
    assert results.candidate.id == candidate.id
    assert results.counts == {"proposed": 4, "applied": 0, "review": 1, "rejected": 3}


def test_collisions_go_to_review_and_distinct_orders_cannot_link() -> None:
    candidate = CandidateSnapshot({
        "a": _order("a", "delivrd"), "b": _order("b", "cancelled", source="reference"),
        "c": _order("c", "delivered", external="0002"),
    }, policies={"reference": SourcePolicy(authoritative_fields=("status",))})
    patches = [
        _patch(candidate, "semantic"),
        _patch(candidate, "conflict", proposed="cancelled", worker="W8", evidence={"reference_row_ids": ["b"]}),
        _patch(candidate, "unsafe-link", field="duplicate_of", old=None, proposed="c", worker="W5",
               action="soft_duplicate"),
    ]
    result = integrate_patches(candidate, patches, job_id="j", stage_id="s", settings=Settings.load())
    assert result.counts == {"proposed": 3, "applied": 0, "review": 3, "rejected": 0}
    assert {entry.reason for entry in result.audit} == {"colliding_proposals", "link_evidence_failed"}
    assert result.candidate.id == candidate.id


def test_valid_soft_duplicate_preserves_both_rows() -> None:
    candidate = CandidateSnapshot({"a": _order("a", "delivered"), "b": _order("b", "delivered")})
    patch = _patch(candidate, "link", field="duplicate_of", old=None, proposed="b", worker="W5",
                   action="soft_duplicate")
    result = integrate_patches(candidate, [patch], job_id="j", stage_id="s", settings=Settings.load())
    assert set(result.candidate.records) == {"a", "b"}
    assert result.candidate.annotations["a"]["duplicate_of"] == "b"
    assert result.audit[0].status == "applied" and result.audit[0].before is None


def test_write_failure_rolls_back_candidate_and_audit(tmp_path: Path) -> None:
    candidate = CandidateSnapshot({"a": _order("a", "delivrd")})
    patch = _patch(candidate, "edit")
    with CandidateStore(tmp_path / "stage.sqlite") as store:
        store.initialize("job", candidate)
        store.connection.execute("""
            CREATE TRIGGER simulate_audit_failure BEFORE INSERT ON patch_audit
            BEGIN SELECT RAISE(ABORT, 'simulated audit failure'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="simulated"):
            store.stage("job", "wave", [patch], expected_base=candidate.id)
        assert store.initialize("job", candidate).id == candidate.id and store.audit("job") == ()
        store.connection.execute("DROP TRIGGER simulate_audit_failure")
        assert store.stage("job", "wave", [patch], expected_base=candidate.id).counts["applied"] == 1
        with pytest.raises(ValueError, match="different request"):
            store.stage("job", "wave", [], expected_base=candidate.id)
        with pytest.raises(ValueError, match="changed concurrently"):
            store.stage("job", "another", [patch], expected_base=candidate.id)


def test_format_wave_supplies_a_typed_view_to_duplicate_wave(tmp_path: Path) -> None:
    headers = "order_namespace,outlet_id,channel,external_order_id,placed_at,status,gross_amount\n"
    files = (tmp_path / "first.csv", tmp_path / "second.csv")
    files[0].write_text(headers + "ns,shop,pos,0001,2026-04-01T12:30,delivered,INR 600\n", encoding="utf-8")
    files[1].write_text(headers + "ns,shop,pos,0001,2026-04-01T12:30,delivered,600\n", encoding="utf-8")
    sources = [source for path in files for source in read_sources(path)]
    with CandidateStore(":memory:") as store:
        result = orchestrate(sources, store, "links")
    assert [task.worker_id for task in result.tasks] == ["W2", "W5"]
    assert [entry.action for entry in result.audit] == ["typed_shadow", "soft_duplicate"]
    assert result.counts == {"proposed": 2, "applied": 2, "review": 0, "rejected": 0}
    assert len(result.candidate.records) > 2
    original = sources[0].rows[0]
    assert result.candidate.records[original.id].values["gross_amount"] == "INR 600"
    assert "INR 600" in files[0].read_text(encoding="utf-8")
