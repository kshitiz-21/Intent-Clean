"""Apply explicit human decisions through the candidate writer."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import json

from src.contracts import Issue, Patch, WorkerId
from src.integrate import AuditEntry, CandidateSnapshot, CandidateStore, IntegrationResult, _digest
from src.orchestrate import _addresses


@dataclass(frozen=True)
class ReviewItem:
    """One stable review coordinate and its optional staged suggestion."""

    id: str
    code: str
    row_id: str
    field: str
    worker: WorkerId
    action: str
    observed: object
    suggested: object
    evidence: dict
    reason: str


@dataclass(frozen=True)
class Decision:
    """A trusted local operator disposition and optional edited value."""

    id: str
    decision: str
    value: object = None


def load_decisions(path: Path) -> dict[str, Decision]:
    """Read explicit decisions keyed by the IDs in the exported review queue."""

    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("Review decisions must be a JSON list")
    decisions = {}
    for item in items:
        if (not isinstance(item, dict) or set(item) - {"id", "decision", "value"}
                or not isinstance(item.get("id"), str) or item["id"] in decisions
                or item.get("decision") not in ("approve", "reject", "edit")
                or (item["decision"] == "edit") != ("value" in item)):
            raise ValueError("Each review decision needs a unique ID, a valid decision and a value for edit only")
        decisions[item["id"]] = Decision(**item)
    return decisions


def review_queue(snapshot: CandidateSnapshot, issues: Sequence[Issue], audit: Sequence[AuditEntry],
                 taxonomy: Mapping[str, WorkerId]) -> tuple[ReviewItem, ...]:
    """Derive stable review items from open observations and the patch ledger."""

    suggestions = {(item.row_id, item.field): item for item in audit
                   if item.status == "review" and not item.evidence.get("review_decision")}
    queue = {}
    for issue in issues:
        worker = taxonomy[issue.code]
        actions = {"W1": ("__schema_mapping__", "map_schema"), "W2": (issue.column + "_typed", "typed_shadow"),
                   "W3": ("delivery_minutes_estimated", "estimate"), "W4": (issue.column, "replace"),
                   "W5": ("duplicate_of", "soft_duplicate"), "W6": ("outlet_link", "link_outlet"),
                   "W7": ("__anomaly_flag__", "flag_anomaly"), "W8": (issue.column, "replace")}
        field, action = actions[worker]
        for addresses in _addresses(issue):
            for key in sorted(addresses):
                row = snapshot.records.get(key)
                if row is None:
                    continue
                observed = snapshot.annotations.get(key, {}).get(field, row.values.get(field))
                if action == "map_schema":
                    observed = snapshot.annotations.get(key, {}).get(field, row.values.get("header"))
                elif action == "typed_shadow":
                    observed = row.values.get(issue.column)
                suggestion = suggestions.get((key, field))
                is_version_conflict = issue.evidence.get("reason") == "unresolved_order_versions"
                ledger_disagreement = issue.evidence.get("reason") == "authoritative_ledger_mismatch"
                if is_version_conflict or ledger_disagreement:
                    suggestion = None
                if issue.code == "ANOMALY_AMOUNT_SPIKE" and suggestion is None and not ledger_disagreement:
                    continue
                proposed = suggestion.proposed if suggestion else None
                if action == "map_schema" and proposed is None:
                    for item in issue.evidence.get("observations", []):
                        details = item.get("details", {})
                        if details.get("raw_header") == row.values.get("header"):
                            proposed = details.get("canonical_candidate")
                evidence = dict(suggestion.evidence) if suggestion else {}
                if is_version_conflict or ledger_disagreement:
                    evidence.update(issue.evidence)
                if action == "typed_shadow":
                    evidence["source_field"] = issue.column
                review_field = "gross_amount" if ledger_disagreement else field
                review_action = "review" if ledger_disagreement else action
                if is_version_conflict or ledger_disagreement:
                    observed = row.values.get("order_key" if is_version_conflict else review_field)
                reason = evidence.get("reason") if is_version_conflict or ledger_disagreement else (
                    suggestion.reason if suggestion else "open_issue")
                identifier = _digest([issue.code, key, review_field, observed])
                queue[identifier] = ReviewItem(identifier, issue.code, key, review_field, worker, review_action,
                                               observed, proposed, evidence, reason)
    return tuple(queue[key] for key in sorted(queue))


def stage_reviews(store: CandidateStore, job_id: str, stage: str, snapshot: CandidateSnapshot,
                  queue: Sequence[ReviewItem], decisions: Mapping[str, Decision]) -> IntegrationResult:
    """Send approved and edited proposals through the same transactional guards."""

    proposals = []
    trusted = {}
    rejected = {}
    for item in queue:
        decision = decisions.get(item.id)
        if decision is None:
            continue
        if decision.id != item.id or decision.decision not in {"approve", "reject", "edit"}:
            raise ValueError("Invalid review decision")
        row = snapshot.records[item.row_id]
        meta = snapshot.annotations.get(item.row_id, {})
        old = meta.get(item.field, row.values.get(item.field))
        if item.action == "map_schema":
            old = meta.get(item.field, row.values.get("header"))
        value = decision.value if decision.decision == "edit" else item.suggested
        evidence = {**item.evidence, "review_id": item.id}
        proposals.append(Patch(patch_id=f"review-{item.id}", snapshot=snapshot.id, worker_id=item.worker,
                               model_version="human-review", row_id=item.row_id, field=item.field, old=old,
                               proposed=value, confidence=None, evidence=evidence, action=item.action))
        trusted[proposals[-1].patch_id] = decision.decision
        if decision.decision == "reject":
            rejected[proposals[-1].patch_id] = "operator_rejected"
        elif value is None:
            rejected[proposals[-1].patch_id] = "missing_review_value"
    return store.stage(job_id, stage, proposals, expected_base=snapshot.id, rejected_by_dispatch=rejected,
                       reviewed=trusted)
