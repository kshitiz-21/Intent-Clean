"""Export the eight-section verification report and traceable local artifacts."""

from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import asdict
import json
from pathlib import Path

from src.detect import write_document
from src.integrate import AuditEntry, CandidateSnapshot, audit_counts
from src.quality import DATA_WEIGHTS
from src.review import ReviewItem
from src.store import table_rows
from src.verify import ADVISORY, Intake, Verification


def _csv_value(value: object) -> object:
    if isinstance(value, (dict, list, tuple, bool)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n")) or
                                   value.lstrip().startswith(("=", "+", "-", "@"))):
        return "'" + value
    return value


def _csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writerow({field: _csv_value(field) for field in fields})
        writer.writerows({field: _csv_value(row.get(field)) for field in fields} for row in rows)


def export(output: Path, intake: Intake, snapshot: CandidateSnapshot, before: Verification,
           after: Verification, audit: Sequence[AuditEntry], active: Sequence[AuditEntry],
           queue: Sequence[ReviewItem], history: Sequence[dict], failed_signatures: Sequence[str],
           master: Path | None = None) -> dict:
    """Derive the report from verification evidence and the writer's ledger."""

    active_keys = {(entry.stage_id, entry.patch_id) for entry in active}
    ledger = [{**asdict(entry), "retained_branch": (entry.stage_id, entry.patch_id) in active_keys}
              for entry in audit]
    reviews = [{"id": entry.evidence.get("review_id"), "decision": entry.evidence["review_decision"],
                "status": entry.status, "reason": entry.reason,
                "retained": (entry.stage_id, entry.patch_id) in active_keys}
               for entry in audit if entry.evidence.get("review_decision")]
    grouped = {}
    for stage, verification in (("before", before), ("after", after)):
        counts = Counter((issue.code, "blocking" if issue.id in verification.quality.remaining_issues else
                          "advisory" if issue.code in ADVISORY else "blocking")
                         for issue in verification.issues)
        grouped[stage] = [{"code": code, "severity": severity, "batches": count,
                           "rows": len({row_id for issue in verification.issues if issue.code == code
                                        for row_id in issue.row_ids})}
                          for (code, severity), count in sorted(counts.items())]
    unresolved = {"issues": [issue.model_dump(mode="json") for issue in after.issues],
                  "blockers": after.quality.remaining_issues, "quarantine": dict(intake.quarantine)}
    accounting = {**audit_counts(audit), "applied_on_retained_branch": sum(x.status == "applied" for x in active)}
    report = {
        "1_verdict": {**after.quality.model_dump(mode="json"), "master_version": master.name if master else None},
        "2_quality_scores": {"before": before.quality.metrics, "after": after.quality.metrics,
                             "before_Q": before.quality.score, "after_Q": after.quality.score,
                             "before_denominators": before.dimensions, "after_denominators": after.dimensions,
                             "data_quality": {"version": 2, "weights": DATA_WEIGHTS,
                                              "before": before.data_quality.report(), "after": after.data_quality.report(),
                                              "resolved_sites": len(before.data_quality.actionable_sites - after.data_quality.actionable_sites),
                                              "new_sites": len(after.data_quality.actionable_sites - before.data_quality.actionable_sites),
                                              "open_sites": len(after.data_quality.actionable_sites)},
                             "na_policy": "A zero denominator is N/A. Q renormalizes applicable weights."},
        "3_issues_found": {**grouped, "unresolved_duplicate_rows": after.suspected_duplicates},
        "4_patch_accounting": accounting,
        "5_hard_gates": {name: asdict(gate) for name, gate in after.gates.items()},
        "6_financial_reconciliation": {"amounts": list(after.reconciliation), "exclusions": [
            {"row_id": key, "duplicate_of": snapshot.annotations[key]["duplicate_of"]}
            for key, disposition in sorted(after.row_dispositions.items()) if disposition == "excluded"],
            "estimate_count": after.estimates},
        "7_review_queue": {"decisions": reviews, "open": [asdict(item) for item in queue]},
        "8_audit_trail_and_limits": {"iterations": list(history), "failed_patch_signatures": list(failed_signatures),
                                    "audit_csv": "audit.csv", "patches": ledger, "unresolved": unresolved,
                                    "warnings": ["Q measures observable quality, not factual accuracy.",
                                                 "Amounts without explicit currency are reconciled in source-local units.",
                                                 "Anomaly flags indicate observations requiring investigation."]},
    }
    write_document(output / "report.json", report)
    write_document(output / "unresolved.json", unresolved)
    _csv(output / "audit.csv", ledger, [*AuditEntry.__dataclass_fields__, "retained_branch"])
    cleaned = output / ("cleaned-" + after.quality.status.lower())
    cleaned.mkdir()
    if after.quality.status != "REJECTED":
        for name, records in sorted(table_rows(snapshot, after).items()):
            fields = sorted(set().union(*(record.keys() for record in records)))
            _csv(cleaned / f"{name}.csv", records, fields)
    return report
