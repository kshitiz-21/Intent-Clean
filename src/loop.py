"""Run the local IntentClean verification pipeline on CSV or XLSX files."""

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.contracts import Issue, WorkerId
from src.detect import findings, make_issues
from src.ingest import ingest
from src.integrate import AuditEntry, CandidateSnapshot, CandidateStore
from src.orchestrate import _project, initial_candidate, orchestrate, patch_signature
from src.profile import Profile, Profiler, RawRow, Source, Settings
from src.report import export
from src.review import Decision, ReviewItem, load_decisions, review_queue, stage_reviews
from src.store import publish
from src.verify import Intake, Verification, verify
from src.workers import WORKERS, SourcePolicy, Worker, load_worker

MAX_ROUNDS = 5
MIN_IMPROVEMENT = .001

Step = Callable[[CandidateSnapshot, int, frozenset[str]], CandidateSnapshot]
ProfileIssues = Callable[[CandidateSnapshot], Sequence[Issue]]


@dataclass(frozen=True)
class LoopResult:
    """The selected snapshot, its evidence and the complete iteration history."""

    snapshot: CandidateSnapshot
    before: Verification
    after: Verification
    audit: tuple[AuditEntry, ...]
    active: tuple[AuditEntry, ...]
    queue: tuple[ReviewItem, ...]
    history: tuple[dict, ...]
    failed_signatures: frozenset[str]


def run_loop(store: CandidateStore, job_id: str, intake: Intake, profile: ProfileIssues, step: Step,
             decisions: Mapping[str, Decision] | None = None) -> LoopResult:
    """Reprofile candidates, restore the best safe head and bound every retry."""

    decisions = decisions or {}
    remaining = dict(decisions)
    settings = store.settings
    taxonomy = settings.rules["issue_codes"]
    best = store.initialize(job_id, intake.original)
    if best.id != intake.original.id or store.audit(job_id):
        raise ValueError("Verification jobs require a fresh candidate ledger")
    before = best_result = verify(intake, best, issues=profile(best), settings=settings)
    active: tuple[AuditEntry, ...] = ()
    failed = set()
    history = []
    stagnant = 0
    for iteration in range(1, MAX_ROUNDS + 1):
        if best_result.committable and not remaining and (iteration > 1 or not best_result.issues):
            break
        walked = len(store.audit(job_id))
        candidate = step(best, iteration, frozenset(failed))
        proposed = store.audit(job_id)[walked:]
        current_issues = profile(candidate)
        queue = review_queue(candidate, current_issues, (*active, *proposed), taxonomy)
        matched = {item.id: remaining.pop(item.id) for item in queue if item.id in remaining}
        if matched:
            candidate = stage_reviews(store, job_id, f"phase5-round-{iteration}-review", candidate, queue,
                                      matched).candidate
            proposed = store.audit(job_id)[walked:]
            current_issues = profile(candidate)
        evaluated = verify(intake, candidate, issues=current_issues, audit=(*active, *proposed), settings=settings)
        improvement = evaluated.quality.score - best_result.quality.score
        # Issue identity includes a snapshot hash. Compare unresolved counts for progress.
        fewer_blockers = len(evaluated.quality.remaining_issues) < len(best_result.quality.remaining_issues)
        hard = evaluated.quality.hard_failures
        if hard:
            failed.update(patch_signature(entry) for entry in proposed if entry.status == "applied")
        safe = not hard
        improved = (safe and (not best_result.quality.gates_passed or evaluated.committable or
                              (improvement >= -1e-12 and fewer_blockers) or
                              (improvement >= MIN_IMPROVEMENT and
                               len(evaluated.quality.remaining_issues) <= len(best_result.quality.remaining_issues))))
        reviewed_safe = (safe and bool(matched) and improvement >= -1e-12 and
                         len(evaluated.quality.remaining_issues) <= len(best_result.quality.remaining_issues))
        if improved or reviewed_safe:
            best, best_result, active = candidate, evaluated, (*active, *proposed)
            stagnant = 0 if improved else stagnant + 1
            status = "retained"
        else:
            if candidate.id != best.id:
                best = store.restore(job_id, candidate.id, best.id, f"round-{iteration}")
            # A no-op still has an auditable disposition associated with the retained head.
            if candidate.id == best.id:
                active = (*active, *proposed)
            stagnant += 1
            status = "rolled_back" if candidate.id != best.id else "no_change"
        history.append({"round": iteration, "candidate": candidate.id, "retained": best.id, "status": status,
                        "Q": evaluated.quality.score, "improvement": improvement, "hard_failures": hard,
                        "blocking_count": len(evaluated.quality.remaining_issues)})
        if stagnant >= 2:
            break
    if remaining:
        raise ValueError("Review decision IDs did not match this input's current queue")
    # Re-check raw evidence even following the final rollback or a no-op.
    final = verify(intake, best, issues=profile(best), audit=active, settings=settings)
    queue = review_queue(best, final.issues, active, taxonomy)
    return LoopResult(best, before, final, store.audit(job_id), active, queue, tuple(history), frozenset(failed))


def _source_intake(paths: Sequence[Path], settings: Settings, settlement_grain: str | None,
                   complete_item_ledger: bool, policies: Mapping[str, SourcePolicy] | None = None,
                   ) -> tuple[Intake, list[Source], Profile]:
    sources = []
    raw_hashes = {}
    parsed = set()
    quarantine = {}
    source_grains = {}
    formula_points = set()
    n_input = 0
    for path in paths:
        key = str(path)
        loaded = ingest(path, source_id=key, settlement_grain=settlement_grain)
        n_input += loaded.n_input
        raw_hashes[path] = loaded.source_file_hash
        for sheet in loaded.sheets:
            unavailable = sheet.table is None or sheet.grain_problem is not None
            source_key = key if path.suffix.casefold() == ".csv" else f"{key}#{sheet.name}"
            if sheet.grain:
                source_grains[source_key] = sheet.grain
            source_rows = tuple(item.row for item in sheet.quarantined if item.row.values) if unavailable else sheet.parsed
            sources.append(Source(source_key, sheet.table if not unavailable else None, sheet.headers,
                                  tuple(RawRow(row.row_id, row.values, row.formulas, row.source_row)
                                        for row in source_rows), loaded.source_file_hash,
                                  path.suffix.casefold() == ".xlsx", sheet.grain_problem, sheet.candidates))
            parsed.update(row.row_id for row in sheet.parsed)
            quarantine.update((item.row.row_id, item.reason) for item in sheet.quarantined)
            formula_points.update((row.row_id, column) for row in sheet.parsed for column in row.formulas)
    base_profile = Profiler(settings).build(sources)
    base = initial_candidate(sources, settings, base_profile, policies)
    formulas = frozenset((row.id, base_profile.alignments.get(source.key, {}).get(column, column))
                         for source in sources for row in source.rows for column in row.formulas
                         if (row.id, column) in formula_points)
    return (Intake(base, raw_hashes, n_input, frozenset(parsed), quarantine, complete_item_ledger, formulas, source_grains),
            sources, base_profile)


def pipeline(paths: Sequence[Path], output: Path, *, decisions: Mapping[str, Decision] | None = None,
             settlement_grain: str | None = None, complete_item_ledger: bool = False,
             workers: Mapping[WorkerId, Worker] | None = None,
             policies: Mapping[str, SourcePolicy] | None = None) -> LoopResult:
    """Validate local inputs and export a verified master or a labelled candidate."""

    paths = list(dict.fromkeys(path.resolve(strict=True) for path in paths))
    if not paths:
        raise ValueError("Provide at least one CSV or XLSX input")
    settings = Settings.load()
    intake, sources, baseline = _source_intake(paths, settings, settlement_grain, complete_item_ledger, policies)
    profiler = Profiler(settings)

    def profile(candidate: CandidateSnapshot) -> list[Issue]:
        projected = profiler.build(_project(sources, baseline, candidate))
        return make_issues(candidate.id, findings(projected.candidates, None, "rules"), settings)

    output.mkdir(parents=True, exist_ok=False)
    with CandidateStore(output / "candidate.sqlite", settings) as store:
        job = "verification"

        def step(base: CandidateSnapshot, iteration: int, failed: frozenset[str]) -> CandidateSnapshot:
            return orchestrate(sources, store, job, workers=workers, policies=policies, starting=base,
                               stage_prefix=f"phase5-round-{iteration}", failed_signatures=failed).candidate

        result = run_loop(store, job, intake, profile, step, decisions)
    master = (publish(output / "master", result.snapshot, result.after, intake)
              if result.after.committable else None)
    export(output, intake, result.snapshot, result.before, result.after, result.audit, result.active,
           result.queue, result.history, sorted(result.failed_signatures), master)
    return result


def main() -> None:
    """Run the verification pipeline and print the actual verdict."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New local directory for this run")
    parser.add_argument("--rules-only", action="store_true", help="Use the explicitly selected rules-only run mode")
    parser.add_argument("--decisions", type=Path, help="Apply review IDs from a prior report on the same input")
    parser.add_argument("--settlement-grain", choices=("payout", "line"))
    parser.add_argument("--complete-item-ledger", action="store_true",
                        help="Declare that item line totals must reconcile with gross orders in the same units")
    args = parser.parse_args()
    try:
        workers = {} if args.rules_only else {key: load_worker(key) for key in WORKERS}
        decisions = load_decisions(args.decisions) if args.decisions else None
        result = pipeline(args.inputs, args.output, decisions=decisions, settlement_grain=args.settlement_grain,
                          complete_item_ledger=args.complete_item_ledger, workers=workers)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    quality = result.after.quality
    print(f"{quality.status} Q={quality.score:.6f} gates_passed={quality.gates_passed} "
          f"blockers={len(quality.remaining_issues)} rounds={len(result.history)}")


if __name__ == "__main__":
    main()
