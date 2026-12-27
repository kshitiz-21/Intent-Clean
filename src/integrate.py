"""Transactional candidate staging and an append-only patch audit ledger."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from types import MappingProxyType
from typing import Any, Literal

from src.contracts import Patch
from src.ingest import _header_key
from src.order_replays import (authoritative_line_totals, ledger_replay_signature, order_gross, replay_duration,
                               replay_signature, same_keyed_replay)
from src.profile import DATE_FIELDS, Settings, decimal_value, iso_value
from src.verification_values import date_options, temporal
from src.workers import WORKERS, ReadOnlySnapshot, Record, SourcePolicy, header_id

Scalar = str | float | int | bool | None
Status = Literal["applied", "review", "rejected"]
ACTIONS = {
    "map_schema": {"W1"}, "typed_shadow": {"W2"}, "estimate": {"W3"}, "replace": {"W4", "W8"},
    "soft_duplicate": {"W5"}, "link_outlet": {"W6"}, "flag_anomaly": {"W7"},
}


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _digest(value: object) -> str:
    return sha256(_json(value).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class CandidateSnapshot:
    """Content-addressed candidate with immutable observed rows and staged metadata."""

    records: Mapping[str, Record]
    annotations: Mapping[str, Mapping[str, Scalar]] = field(default_factory=dict)
    policies: Mapping[str, SourcePolicy] = field(default_factory=dict)
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    id: str = field(init=False)

    def __post_init__(self) -> None:
        if any(key != row.id for key, row in self.records.items()) or not self.annotations.keys() <= self.records.keys():
            raise ValueError("Invalid candidate coordinates")
        object.__setattr__(self, "records", MappingProxyType(dict(self.records)))
        object.__setattr__(self, "annotations", MappingProxyType({
            key: MappingProxyType(dict(values)) for key, values in self.annotations.items()
        }))
        object.__setattr__(self, "policies", MappingProxyType(dict(self.policies)))
        object.__setattr__(self, "source_hashes", MappingProxyType(dict(self.source_hashes)))
        object.__setattr__(self, "id", _digest(self.payload()))

    @classmethod
    def from_readonly(cls, snapshot: ReadOnlySnapshot, *,
                      source_hashes: Mapping[str, str] | None = None) -> "CandidateSnapshot":
        """Start a candidate from a Phase 3 read-only snapshot."""

        return cls(snapshot.records, policies=snapshot.policies, source_hashes=source_hashes or {})

    def payload(self) -> dict[str, Any]:
        """Serialize the versioned content for hashing, persistence and export."""

        return {
            "records": {key: {"id": row.id, "table": row.table, "source": row.source,
                              "values": dict(row.values), "source_row": row.source_row}
                        for key, row in self.records.items()},
            "annotations": {key: dict(values) for key, values in self.annotations.items()},
            "policies": {key: asdict(policy) for key, policy in self.policies.items()},
            "source_hashes": dict(self.source_hashes),
        }

    def comparable_record(self, row: Record) -> Record:
        """Give downstream comparisons a typed view while retaining the recorded text."""

        shadows = {
            name.removesuffix("_typed"): value
            for name, value in self.annotations.get(row.id, {}).items()
            if name.endswith("_typed") and isinstance(value, str)
        }
        return replace(row, values={**row.values, **shadows}) if shadows else row

    @classmethod
    def decode(cls, payload: dict[str, Any]) -> "CandidateSnapshot":
        """Restore immutable records and tuple-valued source declarations."""

        policies = {}
        for source, fields in payload["policies"].items():
            policies[source] = SourcePolicy(**{
                **fields,
                "mappings": tuple(tuple(pair) for pair in fields["mappings"]),
                "authoritative_fields": tuple(fields["authoritative_fields"]),
                "rating_scales": tuple(fields["rating_scales"]) if fields["rating_scales"] is not None else None,
            })
        return cls({key: Record(**row) for key, row in payload["records"].items()}, payload["annotations"], policies,
                   payload.get("source_hashes", {}))


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One proposal and its actual outcome on a candidate snapshot."""

    job_id: str
    stage_id: str
    base_snapshot: str
    candidate_snapshot: str
    patch_id: str
    row_id: str
    field: str
    worker_id: str
    model_version: str
    confidence: float | None
    action: str
    expected_old: object
    before: object
    proposed: object
    after: object
    evidence: dict[str, object]
    status: Status
    reason: str


@dataclass(frozen=True, slots=True)
class IntegrationResult:
    """A persisted candidate and accounting for all proposals in its batch."""

    candidate: CandidateSnapshot
    audit: tuple[AuditEntry, ...]

    @property
    def counts(self) -> dict[str, int]:
        return audit_counts(self.audit)


def audit_counts(entries: Sequence[AuditEntry]) -> dict[str, int]:
    """Count the mutually exclusive dispositions in the patch ledger."""

    totals = {"proposed": len(entries), "applied": 0, "review": 0, "rejected": 0}
    for entry in entries:
        totals[entry.status] += 1
    return totals


def canonical_replay_patches(candidate: CandidateSnapshot, settings: Settings) -> list[Patch]:
    """Choose one stable representative for each fully equivalent keyed replay group."""

    groups = defaultdict(list)
    disputed = defaultdict(list)
    ledger = authoritative_line_totals(candidate.records, candidate.policies)
    linked_to = {meta["duplicate_of"] for meta in candidate.annotations.values() if meta.get("duplicate_of")}
    def order(row: Record) -> tuple[str, int, str]:
        return row.source, row.source_row or 0, row.id
    for row in candidate.records.values():
        if candidate.annotations.get(row.id, {}).get("duplicate_of"):
            continue
        policy = candidate.policies.get(row.source)
        if (signature := replay_signature(row, settings, policy)) is not None:
            total = ledger.get(row.values["order_key"])
            if (without_gross := ledger_replay_signature(row, settings, policy, total)) is not None:
                disputed[without_gross].append((row, signature))
            else:
                groups[signature].append(row)
    for signature, observations in disputed.items():
        total = ledger[signature[0][0]]
        if any(order_gross(row, candidate.policies.get(row.source)) == total for row, _ in observations):
            groups[signature].extend(row for row, _ in observations)
        else:
            for row, full_signature in observations:
                groups[full_signature].append(row)
    patches = []
    for observations in groups.values():
        timings = defaultdict(list)
        for row in observations:
            timings[replay_duration(row, settings)].append(row)
        nonblank = [key for key in timings if key is not None]
        if len(nonblank) == 1 and nonblank[0][0] == "observed" and None in timings:
            timings[nonblank[0]].extend(timings.pop(None))
        for rows in timings.values():
            if len(rows) < 2:
                continue
            representative = min(rows, key=lambda row: (order_gross(row, candidate.policies.get(row.source))
                                                         != ledger.get(row.values["order_key"]),
                                                         replay_duration(row, settings) is None,
                                                         row.id not in linked_to, order(row)))
            for row in sorted(rows, key=order):
                if row.id == representative.id or row.id in linked_to:
                    continue
                total = ledger.get(row.values["order_key"])
                if not same_keyed_replay(row, representative, settings, candidate.policies, total):
                    continue
                ledger_resolution = order_gross(row, candidate.policies.get(row.source)) != order_gross(
                    representative, candidate.policies.get(representative.source))
                proof = {"proof": "authoritative_item_ledger" if ledger_resolution else
                         "compatible_keyed_order_observations", "order_key": row.values["order_key"]}
                if ledger_resolution:
                    proof["ledger_currency"], ledger_amount = total
                    proof["ledger_gross"] = str(ledger_amount)
                patches.append(Patch(patch_id=_digest([candidate.id, "canonical_replay", row.id, representative.id]),
                                     snapshot=candidate.id, worker_id="W5", model_version="keyed-replay-rule-v1",
                                     row_id=row.id, field="duplicate_of", old=None, proposed=representative.id,
                                     confidence=None, evidence=proof, action="soft_duplicate"))
    return patches


def _preflight(
    candidate: CandidateSnapshot, patch: Patch, settings: Settings,
    human: bool = False, ledger: Mapping | None = None,
) -> tuple[Status, str, Scalar]:
    """Check observed values and the narrow action contract for this worker."""

    row = candidate.records.get(patch.row_id)
    meta = candidate.annotations.get(patch.row_id, {})
    before = row.values.get(patch.field) if row else None
    if patch.field == "__schema_mapping__" and row:
        before = meta.get(patch.field, row.values.get("header"))
    elif patch.field in meta:
        before = meta[patch.field]
    if patch.snapshot != candidate.id:
        return "rejected", "stale_snapshot", before
    if row is None:
        return "rejected", "unknown_row", None
    definition = settings.schema["tables"].get(row.table, {})
    forbidden = {*settings.schema["record_provenance"]["immutable"], *definition.get("protected_fields", ())}
    if patch.field in forbidden:
        return "rejected", "protected_field", before
    if type(patch.old) is not type(before) or patch.old != before:
        return "rejected", "old_value_mismatch", before
    if not definition:
        return "rejected", "unknown_table", before
    action = patch.action
    if action == "review":
        return "review", "worker_requested_review", before
    if patch.worker_id not in ACTIONS.get(action, ()):
        return "rejected", "action_worker_mismatch", before

    value = patch.proposed
    if action == "replace":
        if patch.field not in definition.get("fields", ()) or patch.field not in row.values:
            return "rejected", "unknown_column", before
        if not isinstance(value, str):
            return "rejected", "invalid_replacement", before
        if patch.worker_id == "W4":
            aliases = settings.aliases["values"].get(row.table, {}).get(patch.field, {})
            if not isinstance(before, str) or before.strip().casefold() not in {
                alias.casefold() for alias in aliases.get(value, ())
            }:
                return "review", "unapproved_dictionary_replacement", before
        elif row.table != "orders" or patch.field != "status" or value not in (
            settings.aliases["values"]["orders"]["status"]
        ):
            return "review", "unsupported_conflict_replacement", before
        else:
            ids = patch.evidence.get("reference_row_ids")
            if not isinstance(ids, (list, tuple)) or any(not isinstance(key, str) for key in ids):
                return "review", "conflict_reference_missing", before
            peers = tuple((candidate.comparable_record(candidate.records[key]),
                           candidate.policies.get(candidate.records[key].source, SourcePolicy()))
                          for key in dict.fromkeys(ids) if key in candidate.records and key != row.id)
            case = WORKERS["W8"](settings).case(candidate.comparable_record(row), patch.field,
                candidate.policies.get(row.source, SourcePolicy()), peers=peers)
            if case is None or not any(choice.safe and choice.value == value for choice in case.choices):
                return "review", "conflict_evidence_failed", before
    elif action == "map_schema":
        header = row.values.get("header")
        if (
            patch.field != "__schema_mapping__" or not header or row.id != header_id(row.source, header)
            or not isinstance(value, str) or value not in definition.get("fields", ())
        ):
            return "rejected", "invalid_schema_coordinate", before
        if value in row.values.get("occupied", "").split("|"):
            return "review", "schema_target_occupied", before
        normalized = _header_key(header)
        if value in {"gross_amount", "net_sales"} and ("payout" in normalized or "settlement" in normalized):
            return "review", "incompatible_financial_semantics", before
        aliases = settings.aliases["headers"].get(row.table, {}).get(value, ())
        declaration = dict(candidate.policies.get(row.source, SourcePolicy()).mappings).get(header)
        permitted = declaration == value or (declaration is None and (
            normalized == _header_key(value)
            or (value not in {"gross_amount", "net_sales", "payout"} and normalized in {_header_key(a) for a in aliases})
        ))
        if not permitted and not (human and normalized in {_header_key(alias) for alias in aliases}):
            return "review", "schema_semantics_unconfirmed", before
    elif action == "typed_shadow":
        source = patch.field.removesuffix("_typed")
        if (patch.field != f"{source}_typed" or source not in row.values
            or source not in settings.schema["shadow_types"].get(row.table, {})
            or patch.evidence.get("source_field") != source or not isinstance(value, str)
            or not (iso_value(value) is not None if source in DATE_FIELDS else decimal_value(value) is not None)):
            return "rejected", "invalid_typed_shadow", before
        policy = candidate.policies.get(row.source, SourcePolicy())
        case = WORKERS["W2"](settings).case(row, source, policy)
        confirmed_date = (human and source in DATE_FIELDS and not policy.date_order
                          and temporal(value) in date_options(row.values[source]).values())
        if not confirmed_date and (case is None or not any(choice.safe and choice.value == value for choice in case.choices)):
            return "review", "typed_value_not_supported", before
    elif action == "estimate":
        if (row.table != "orders" or patch.field != "delivery_minutes_estimated" or "delivery_minutes" not in row.values
            or row.values.get("delivery_minutes", "").strip().casefold() not in {"", "?", "null", "unknown", "none"}
            or type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 240):
            return "rejected", "invalid_estimate", before
    elif action == "flag_anomaly":
        if row.table != "orders" or patch.field != "__anomaly_flag__" or value is not True:
            return "rejected", "invalid_flag", before
    elif action in {"soft_duplicate", "link_outlet"}:
        field_name = "duplicate_of" if action == "soft_duplicate" else "outlet_link"
        target = candidate.records.get(value) if isinstance(value, str) else None
        if patch.field != field_name or target is None or target.id == row.id:
            return "rejected", "invalid_link_coordinate", before
        if action == "soft_duplicate" and (row.values.get("order_key") or target.values.get("order_key")):
            total = ledger.get(row.values.get("order_key")) if ledger else None
            if not same_keyed_replay(row, target, settings, candidate.policies, total):
                return "review", "keyed_order_observations_disagree", before
        else:
            worker = WORKERS[patch.worker_id](settings)
            policy = candidate.policies.get(row.source, SourcePolicy())
            reference = candidate.policies.get(target.source, SourcePolicy())
            case = worker.case(candidate.comparable_record(row), field_name, policy,
                               peers=((candidate.comparable_record(target), reference),))
            if case is None or not any(choice.safe and choice.value == value for choice in case.choices):
                return "review", "link_evidence_failed", before
        if candidate.annotations.get(target.id, {}).get(field_name) or target.values.get(field_name):
            return "review", "link_target_already_linked", before
        if any(values.get(field_name) == row.id for values in candidate.annotations.values()):
            return "review", "link_would_redirect_existing_reference", before
    if before == value and type(before) is type(value):
        return "rejected", "no_change", before
    return "applied", "accepted_for_staging", before


def integrate_patches(
    candidate: CandidateSnapshot, patches: Sequence[Patch], *, job_id: str, stage_id: str, settings: Settings,
    rejected_by_dispatch: Mapping[str, str] | None = None,
    reviewed: Mapping[str, str] | None = None,
) -> IntegrationResult:
    """Resolve all proposals against one base and apply only compatible changes."""

    if len({patch.patch_id for patch in patches}) != len(patches) or any(not patch.patch_id for patch in patches):
        raise ValueError("Each stage requires unique nonempty patch IDs")
    reviewed = reviewed or {}
    patches = [patch.model_copy(update={"evidence": {
        **{key: value for key, value in patch.evidence.items()
           if key not in {"human_date_confirmation", "review_decision"}},
        **({"review_decision": reviewed[patch.patch_id],
            "human_date_confirmation": patch.action == "typed_shadow"} if patch.patch_id in reviewed else {}),
    }}) for patch in patches]
    ledger = (authoritative_line_totals(candidate.records, candidate.policies)
              if any(patch.action == "soft_duplicate" for patch in patches) else None)
    outcomes = [_preflight(candidate, patch, settings, patch.patch_id in reviewed, ledger) for patch in patches]
    for index, patch in enumerate(patches):
        if reason := (rejected_by_dispatch or {}).get(patch.patch_id):
            outcomes[index] = ("rejected", reason, outcomes[index][2])
    coordinates: dict[tuple[str, str], list[int]] = defaultdict(list)
    schema_targets: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    links: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, (patch, (status, _, _)) in enumerate(zip(patches, outcomes, strict=True)):
        if status in {"applied", "review"}:
            coordinates[patch.row_id, patch.field].append(index)
        if status == "applied" and patch.action == "map_schema":
            row = candidate.records[patch.row_id]
            schema_targets[row.source, row.table, patch.proposed].append(index)
        if status == "applied" and patch.action in {"soft_duplicate", "link_outlet"}:
            links[patch.field, patch.row_id].append(index)

    def review(indices: Sequence[int], reason: str) -> None:
        for index in indices:
            if outcomes[index][0] == "applied":
                outcomes[index] = ("review", reason, outcomes[index][2])

    for indices in coordinates.values():
        if len(indices) < 2:
            continue
        signatures = {_json([patches[i].action, patches[i].proposed]) for i in indices}
        if len(signatures) > 1:
            review(indices, "colliding_proposals")
        else:
            accepted = [i for i in indices if outcomes[i][0] == "applied"]
            for index in accepted[1:]:
                outcomes[index] = ("rejected", "redundant_proposal", outcomes[index][2])
    for indices in schema_targets.values():
        if len({patches[i].row_id for i in indices if outcomes[i][0] == "applied"}) > 1:
            review(indices, "colliding_schema_targets")
    for (column, _), indices in links.items():
        for index in indices:
            if outcomes[index][0] != "applied":
                continue
            targets = [i for i in links.get((column, patches[index].proposed), ()) if outcomes[i][0] == "applied"]
            if targets:
                review([index, *targets], "link_chain_or_cycle")

    records = dict(candidate.records)
    annotations = {key: dict(value) for key, value in candidate.annotations.items()}
    for patch, (status, _, _) in zip(patches, outcomes, strict=True):
        if status != "applied":
            continue
        row = records[patch.row_id]
        if patch.action == "replace":
            records[row.id] = replace(row, values={**row.values, patch.field: patch.proposed})
        else:
            annotations.setdefault(row.id, {})[patch.field] = patch.proposed
            if patch.action == "map_schema":
                header = row.values["header"]
                for target in candidate.records.values():
                    if (target.source == row.source and target.table == row.table
                        and target.id != header_id(target.source, target.values.get("header", ""))
                        and header in target.values and patch.proposed not in records[target.id].values):
                        latest = records[target.id]
                        records[target.id] = replace(latest, values={**latest.values, patch.proposed: latest.values[header]})
    revised = CandidateSnapshot(records, annotations, candidate.policies, candidate.source_hashes)
    audit = tuple(AuditEntry(
        job_id, stage_id, candidate.id, revised.id, patch.patch_id, patch.row_id, patch.field, patch.worker_id,
        patch.model_version, patch.confidence, patch.action, patch.old, before, patch.proposed,
        patch.proposed if status == "applied" else before, patch.evidence, status, reason,
    ) for patch, (status, reason, before) in zip(patches, outcomes, strict=True))
    return IntegrationResult(revised, audit)


class CandidateStore:
    """One SQLite writer for candidate heads and auditable stage receipts."""

    def __init__(self, path: Path | str, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()
        self.connection = sqlite3.connect(path, isolation_level=None)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS candidate_snapshots (
                snapshot_id TEXT PRIMARY KEY, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS candidate_jobs (
                job_id TEXT PRIMARY KEY, initial TEXT NOT NULL REFERENCES candidate_snapshots(snapshot_id),
                head TEXT NOT NULL REFERENCES candidate_snapshots(snapshot_id)
            );
            CREATE TABLE IF NOT EXISTS candidate_stages (
                job_id TEXT NOT NULL REFERENCES candidate_jobs(job_id), stage_id TEXT NOT NULL,
                request_sha TEXT NOT NULL, resulting_snapshot TEXT NOT NULL REFERENCES candidate_snapshots(snapshot_id),
                PRIMARY KEY (job_id, stage_id)
            );
            CREATE TABLE IF NOT EXISTS patch_audit (
                sequence INTEGER PRIMARY KEY, job_id TEXT NOT NULL, stage_id TEXT NOT NULL,
                patch_id TEXT NOT NULL, entry TEXT NOT NULL,
                FOREIGN KEY (job_id, stage_id) REFERENCES candidate_stages(job_id, stage_id),
                UNIQUE (job_id, stage_id, patch_id)
            );
            CREATE TABLE IF NOT EXISTS candidate_rollbacks (
                job_id TEXT NOT NULL REFERENCES candidate_jobs(job_id), round_id TEXT NOT NULL,
                from_snapshot TEXT NOT NULL REFERENCES candidate_snapshots(snapshot_id),
                to_snapshot TEXT NOT NULL REFERENCES candidate_snapshots(snapshot_id),
                PRIMARY KEY (job_id, round_id)
            );
        """)

    def __enter__(self) -> "CandidateStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.connection.close()

    @contextmanager
    def _transaction(self):
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def _save(self, snapshot: CandidateSnapshot) -> None:
        self.connection.execute("INSERT OR IGNORE INTO candidate_snapshots VALUES (?, ?)",
                                (snapshot.id, _json(snapshot.payload())))

    def _load(self, identifier: str) -> CandidateSnapshot:
        row = self.connection.execute("SELECT payload FROM candidate_snapshots WHERE snapshot_id = ?",
                                      (identifier,)).fetchone()
        candidate = CandidateSnapshot.decode(json.loads(row[0]))
        if candidate.id != identifier:
            raise ValueError("Candidate payload does not match its snapshot hash")
        return candidate

    def initialize(self, job_id: str, initial: CandidateSnapshot) -> CandidateSnapshot:
        """Create the job or verify its original snapshot for a retry."""

        if not job_id:
            raise ValueError("A nonempty job ID is required")
        with self._transaction():
            row = self.connection.execute("SELECT initial, head FROM candidate_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row:
                if row[0] != initial.id:
                    raise ValueError("Job ID already belongs to another initial snapshot")
                return self._load(row[1])
            self._save(initial)
            self.connection.execute("INSERT INTO candidate_jobs VALUES (?, ?, ?)", (job_id, initial.id, initial.id))
            return initial

    def audit(self, job_id: str, stage_id: str | None = None) -> tuple[AuditEntry, ...]:
        """Read the ordered, persisted patch ledger."""

        query = "SELECT entry FROM patch_audit WHERE job_id = ?"
        params = (job_id,)
        if stage_id is not None:
            query += " AND stage_id = ?"
            params += (stage_id,)
        return tuple(AuditEntry(**json.loads(row[0])) for row in
                     self.connection.execute(query + " ORDER BY sequence", params))

    def restore(self, job_id: str, expected_head: str, target: str, round_id: str) -> CandidateSnapshot:
        """Atomically restore a previously published head of this candidate job."""

        with self._transaction():
            row = self.connection.execute("SELECT initial, head FROM candidate_jobs WHERE job_id = ?",
                                          (job_id,)).fetchone()
            if row is None or row[1] != expected_head:
                raise ValueError("Candidate head changed concurrently")
            if target != row[0] and not self.connection.execute(
                "SELECT 1 FROM candidate_stages WHERE job_id = ? AND resulting_snapshot = ?", (job_id, target)
            ).fetchone():
                raise ValueError("Rollback target does not belong to the job")
            self.connection.execute("INSERT INTO candidate_rollbacks VALUES (?, ?, ?, ?)",
                                    (job_id, round_id, expected_head, target))
            self.connection.execute("UPDATE candidate_jobs SET head = ? WHERE job_id = ?", (target, job_id))
            return self._load(target)

    def stage(self, job_id: str, stage_id: str, patches: Sequence[Patch], *,
              expected_base: str | None = None, rejected_by_dispatch: Mapping[str, str] | None = None,
              reviewed: Mapping[str, str] | None = None) -> IntegrationResult:
        """Stage a batch atomically and return identical receipts for exact retries."""

        if not stage_id:
            raise ValueError("A nonempty stage ID is required")
        request = [expected_base, dict(rejected_by_dispatch or {}), [patch.model_dump(mode="json") for patch in patches]]
        if reviewed:
            request.append(dict(reviewed))
        request_sha = _digest(request)
        with self._transaction():
            receipt = self.connection.execute(
                "SELECT request_sha, resulting_snapshot FROM candidate_stages WHERE job_id = ? AND stage_id = ?",
                (job_id, stage_id),
            ).fetchone()
            if receipt:
                if receipt[0] != request_sha:
                    raise ValueError("Stage ID already has a different request")
                return IntegrationResult(self._load(receipt[1]), self.audit(job_id, stage_id))
            head = self.connection.execute("SELECT head FROM candidate_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if head is None:
                raise ValueError("Candidate job must be initialized")
            if expected_base is not None and head[0] != expected_base:
                raise ValueError("Candidate head changed concurrently")
            result = integrate_patches(self._load(head[0]), patches, job_id=job_id, stage_id=stage_id,
                                       settings=self.settings, rejected_by_dispatch=rejected_by_dispatch,
                                       reviewed=reviewed)
            self._save(result.candidate)
            self.connection.execute("INSERT INTO candidate_stages VALUES (?, ?, ?, ?)",
                                    (job_id, stage_id, request_sha, result.candidate.id))
            self.connection.executemany(
                "INSERT INTO patch_audit(job_id, stage_id, patch_id, entry) VALUES (?, ?, ?, ?)",
                [(entry.job_id, entry.stage_id, entry.patch_id, _json(asdict(entry))) for entry in result.audit],
            )
            self.connection.execute("UPDATE candidate_jobs SET head = ? WHERE job_id = ?", (result.candidate.id, job_id))
            return result
