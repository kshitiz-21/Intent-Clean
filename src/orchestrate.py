"""Run Phase 4 stages on local data and export candidate and audit artifacts."""

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from src.contracts import Issue, Patch, Task, WorkerId
from src.detect import findings, make_issues, write_document
from src.integrate import AuditEntry, CandidateSnapshot, CandidateStore, _digest, audit_counts, canonical_replay_patches
from src.profile import Profile, Profiler, RawRow, Settings, Source, read_sources
from src.router import Route, Router, RouterModel
from src.scheduler import STAGES, schedule
from src.workers import WORKERS, ReadOnlySnapshot, SourcePolicy, Worker, header_id, prepare_snapshot


@dataclass(frozen=True, slots=True)
class PendingIssue:
    """An observation still awaiting evidence or a compatible proposal."""

    issue: Issue
    reason: str


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    """Candidate-stage results and the inputs necessary for later verification."""

    candidate: CandidateSnapshot
    tasks: tuple[Task, ...]
    routes: tuple[Route, ...]
    audit: tuple[AuditEntry, ...]
    unresolved: tuple[PendingIssue, ...]

    @property
    def counts(self) -> dict[str, int]:
        return audit_counts(self.audit)


def _project(
    sources: Sequence[Source], initial: Profile, candidate: CandidateSnapshot,
) -> list[Source]:
    """Reprofile staged schema and observed edits through a temporary source view."""

    result = []
    for source in sources:
        alignment = initial.alignments.get(source.key, {})
        if source.table is None:
            result.append(source)
            continue
        columns = {}
        backing = {}
        for raw in source.headers:
            mapped = candidate.annotations.get(header_id(source.key, raw), {}).get("__schema_mapping__")
            columns[raw] = mapped if isinstance(mapped, str) else raw
            backing[raw] = columns[raw] if isinstance(mapped, str) else alignment.get(raw, raw)
        rows = []
        for raw in source.rows:
            record = candidate.records.get(raw.id)
            if record is not None:
                record = candidate.comparable_record(record)
            values = {
                columns[column]: record.values.get(backing[column], value)
                if record is not None and column not in raw.formulas else value
                for column, value in raw.values.items()
                if column in columns
            }
            rows.append(RawRow(raw.id, values, tuple(columns.get(name, name) for name in raw.formulas), raw.source_row))
        result.append(replace(source, headers=tuple(columns.values()), rows=tuple(rows)))
    return result


def _addresses(issue: Issue) -> list[set[str]]:
    """Return one target set per detector observation for patch authorization."""

    observations = issue.evidence.get("observations")
    if not isinstance(observations, (list, tuple)) or not observations:
        return [set(issue.row_ids)]
    addresses = []
    for item in observations:
        ids = set(item.get("row_ids", ()))
        details = item.get("details", {})
        if not ids and (raw := details.get("raw_header")):
            ids.add(header_id(str(issue.evidence.get("source", "")), raw))
        addresses.append(ids)
    return addresses


def initial_candidate(sources: Sequence[Source], settings: Settings, profile: Profile,
                      policies: Mapping[str, SourcePolicy] | None = None) -> CandidateSnapshot:
    """Build the immutable baseline shared by orchestration and verification."""

    initial = prepare_snapshot("initial", sources, (), policies=policies, settings=settings, profile=profile)
    return CandidateSnapshot.from_readonly(initial, source_hashes={source.key: source.digest for source in sources})


def patch_signature(proposal: Patch | AuditEntry) -> str:
    """Identify identical changes independently of the wave or snapshot hash."""

    old = proposal.old if isinstance(proposal, Patch) else proposal.expected_old
    return _digest([proposal.row_id, proposal.field, proposal.worker_id, proposal.action, old, proposal.proposed])


def _dispatch(
    task: Task, worker: Worker, snapshot: ReadOnlySnapshot, issues: Mapping[str, Issue],
) -> tuple[list[Patch], dict[str, str]]:
    """Authorize worker output against its task and preserve rejected proposals for audit."""

    patches = []
    rejected = {}
    for patch in worker.predict(task, snapshot):
        assigned = patch.evidence.get("issue_ids")
        if (patch.worker_id != task.worker_id or not isinstance(assigned, (tuple, list)) or not assigned
            or any(not isinstance(key, str) or key not in task.issue_ids for key in assigned)):
            rejected[patch.patch_id] = "proposal_outside_worker_task"
        else:
            associated = [issues[key] for key in dict.fromkeys(assigned)]
            targets = []
            for issue in associated:
                field = {
                    "W1": "__schema_mapping__", "W2": f"{issue.column}_typed",
                    "W3": "delivery_minutes_estimated", "W5": "duplicate_of",
                    "W6": "outlet_link", "W7": "__anomaly_flag__",
                }.get(task.worker_id, issue.column)
                if patch.field == field:
                    targets.extend(group for group in _addresses(issue) if patch.row_id in group)
            if not targets:
                rejected[patch.patch_id] = "proposal_outside_issue_coordinates"
            elif patch.worker_id == "W8":
                references = sorted(set().union(*targets) - {patch.row_id})
                patch = patch.model_copy(update={"evidence": {**patch.evidence, "reference_row_ids": references}})
        patches.append(patch)
    return patches, rejected


def orchestrate(
    sources: Sequence[Source], store: CandidateStore, job_id: str, *, router: Router | None = None,
    policies: Mapping[str, SourcePolicy] | None = None, workers: Mapping[WorkerId, Worker] | None = None,
    starting: CandidateSnapshot | None = None, stage_prefix: str = "phase4",
    failed_signatures: frozenset[str] = frozenset(),
) -> OrchestrationResult:
    """Run DAG waves sequentially and stage worker proposals through one writer."""

    settings = store.settings
    profiler = Profiler(settings)
    router = router or Router(settings)
    specialists = {worker: cls(settings) for worker, cls in WORKERS.items()}
    specialists.update(workers or {})
    if len({source.key for source in sources}) != len(sources):
        raise ValueError("Source keys must be unique")
    initial_profile = profiler.build(sources)
    original = initial_candidate(sources, settings, initial_profile, policies)
    store.initialize(job_id, original)
    candidate = original if starting is None else starting
    profile = initial_profile if candidate.id == original.id else profiler.build(_project(sources, initial_profile, candidate))
    completed: list[Task] = []
    routed: list[Route] = []
    pending: list[PendingIssue] = []
    previous_wave: list[str] = []

    def stage_keyed_replays(stage_name: str) -> None:
        nonlocal candidate, profile
        patches = canonical_replay_patches(candidate, settings)
        if not patches:
            return
        rejected = {patch.patch_id: "previously_failed_verification" for patch in patches
                    if patch_signature(patch) in failed_signatures}
        result = store.stage(job_id, f"{stage_prefix}-{stage_name}", patches, expected_base=candidate.id,
                             rejected_by_dispatch=rejected)
        if result.candidate.id != candidate.id:
            candidate = result.candidate
            profile = profiler.build(_project(sources, initial_profile, candidate))

    for index, stage in enumerate(STAGES, 1):
        if "W5" in stage:
            stage_keyed_replays("keyed-replays")
        issues = make_issues(candidate.id, findings(profile.candidates, None, "rules"), settings)
        lookup = {issue.id: issue for issue in issues}
        tasks, routes = router.route(issues, candidate.id)
        plan = [task for task in schedule(tasks) if task.worker_id in stage]
        relevant = {key for task in plan for key in task.issue_ids}
        routed.extend(route for route in routes if route.issue_id in relevant)
        if not plan:
            continue
        within_wave = {task.task_id for task in plan}
        executed = [task.model_copy(update={
            "depends_on": sorted(set(previous_wave) | (set(task.depends_on) & within_wave)),
        }) for task in plan]
        # W1/W2 need source values. Later workers can compare the verified typed shadows.
        records = candidate.records if index <= 2 else {
            key: candidate.comparable_record(row) for key, row in candidate.records.items()
        }
        snapshot = ReadOnlySnapshot(candidate.id, records, tuple(issues), candidate.policies)
        patches = []
        rejected = {}
        for task in executed:
            emitted, invalid = _dispatch(task, specialists[task.worker_id], snapshot, lookup)
            patches.extend(emitted)
            rejected.update(invalid)
        rejected.update({patch.patch_id: "previously_failed_verification" for patch in patches
                         if patch_signature(patch) in failed_signatures})
        result = store.stage(job_id, f"{stage_prefix}-wave-{index}", patches, expected_base=candidate.id,
                             rejected_by_dispatch=rejected)
        disposition: dict[str, list[AuditEntry]] = defaultdict(list)
        for entry in result.audit:
            members = entry.evidence.get("issue_ids")
            if isinstance(members, (list, tuple)):
                for key in members:
                    if isinstance(key, str) and key in relevant:
                        disposition[key].append(entry)
        for key in sorted(relevant):
            issue = lookup[key]
            entries = disposition[key]
            applied = {entry.row_id for entry in entries if entry.status == "applied"}
            if not all(addresses & applied for addresses in _addresses(issue)):
                reason = ("no_worker_proposal" if not entries else
                          "patch_needs_review" if any(entry.status == "review" for entry in entries) else
                          "observation_unresolved")
                pending.append(PendingIssue(issue, reason))
        completed.extend(executed)
        previous_wave = [task.task_id for task in executed]
        if result.candidate.id != candidate.id:
            candidate = result.candidate
            profile = profiler.build(_project(sources, initial_profile, candidate))
    stage_keyed_replays("keyed-replays-after-repairs")
    final_issues = make_issues(candidate.id, findings(profile.candidates, None, "rules"), settings)
    lookup = {issue.id: issue for issue in final_issues}
    _, outcomes = router.route(final_issues, candidate.id)
    for route in outcomes:
        if route.destination == "REVIEW":
            routed.append(route)
            pending.append(PendingIssue(lookup[route.issue_id], route.reason))
    return OrchestrationResult(candidate, tuple(completed), tuple(routed), store.audit(job_id), tuple(pending))


def main() -> None:
    """Stage local Phase 4 results without writing uploaded files or master tables."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--job-id", default="phase4")
    parser.add_argument("--router-model", type=Path)
    parser.add_argument("--settlement-grain", choices=("payout", "line"))
    args = parser.parse_args()
    paths = list(dict.fromkeys(path.resolve() for path in args.inputs))
    outputs = [args.output / name for name in ("candidate.sqlite", "candidate.json", "audit.json", "orchestration.json")]
    if args.router_model:
        paths_to_protect = {*paths, args.router_model.resolve()}
    else:
        paths_to_protect = set(paths)
    if any(path.resolve() in paths_to_protect
           or (path.exists() and any(item.exists() and path.samefile(item) for item in paths_to_protect))
           for path in outputs):
        parser.error("Store Phase 4 outputs separately from source and model files")
    try:
        settings = Settings.load()
        model = RouterModel.load(args.router_model, settings) if args.router_model else None
        sources = [source for path in paths for source in read_sources(path, settlement_grain=args.settlement_grain)]
        args.output.mkdir(parents=True, exist_ok=True)
        with CandidateStore(outputs[0], settings) as store:
            result = orchestrate(sources, store, args.job_id, router=Router(settings, model))
        write_document(outputs[1], {"snapshot": result.candidate.id, **result.candidate.payload()})
        write_document(outputs[2], [asdict(entry) for entry in result.audit])
        write_document(outputs[3], {
            "job_id": args.job_id, "snapshot": result.candidate.id, "patch_accounting": result.counts,
            "tasks": [task.model_dump(mode="json") for task in result.tasks], "routes": [asdict(route) for route in result.routes],
            "unresolved": [{"issue": item.issue.model_dump(mode="json"), "reason": item.reason}
                           for item in result.unresolved],
        })
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Staged {len(result.tasks)} tasks; {result.counts}; {len(result.unresolved)} unresolved issues")


if __name__ == "__main__":
    main()
