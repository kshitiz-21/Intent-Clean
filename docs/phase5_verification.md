# Phase 5 verification

Use Python 3.13 from the repository root with the pinned dependencies installed.
The default run loads the selected local worker release. An explicit
`--rules-only` run is available when the trained local artifacts are absent.

```sh
python -m training.freeze --scale-config config/training_pos_400k.yaml --output data/phase3/qualification
python -m training.retune_w7 --run-root data/phase3/qualification --output data/phase3/qualification/w7-validation.json
python -m training.release_workers --run-root data/phase3/qualification
python -m src.loop tests/fixtures/pos_mg_road.csv --output data/phase5/fixture
python -m pytest -q
```

Training expects the prepared development sets listed in the
[expanded POS benchmark](phase3_pos_benchmark.md). Publication checks the
worker, training-data, artifact, and preprocessing fingerprints. Model
binaries are local. The 421,955 fitting feature rows count worker design
matrix rows once per worker and can include multiple observations or
candidates derived from the same original source row.

## Phase 3 closeout

The measured rerun took 100.05 seconds including preparation. It ran
24 algorithm families across workers plus two extra W2 activation variants.
The W7 policy revalidation took another 51.82 seconds. The benchmark artifact
records each candidate and rules baseline, including support, runtime,
peak traced memory, repair precision and recall, coverage, and damage.
[Development benchmark](../experiments/phase3-release-benchmark.json)
[W7 validation](../experiments/phase3-release-w7-validation.json)
[Release registry](../config/model_registry.yaml)

| Worker | Release status | Validation evidence |
|---|---|---|
| W1 | Rules-only | Mapping macro-F1 1.0000, tied with candidates |
| W2 | Rules-only | Exact conversion accuracy 1.0000, tied with candidates |
| W3 | Review-only random forest | Normalized MAE 0.5020 versus 0.5027 for the median. Repair precision within the evaluation tolerance 0.4361 |
| W4 | Rules-only | Repair F1 1.0000, tied with candidates |
| W5 | Frozen logistic regression | Repair F1 0.9355, precision 1.0000, recall 0.8787 |
| W6 | Frozen logistic regression | Repair F1, precision, and recall each 1.0000 |
| W7 | Review-only rules | With a complete synthetic item ledger, 2,386/2,386 planted anomalies flagged and 0/168 genuine spikes flagged. Without that ledger, the calibrated policies did not meet both validation targets |
| W8 | Rules-only | Top-1 accuracy 0.9295, tied with candidates |

The benchmark treats candidates within 0.01 as near-ties and uses median
validation runtime, peak traced memory, then blueprint order. This accounts
for the W3 random forest selection despite KNN's slightly lower normalized
MAE. The release uses guarded rules when they match or outperform selected
candidates for W1, W2, W4 and W8. W5 and W6 use the selected models after
clearing the 0.95 precision gate. W7 remains advisory during ordinary use.
The ledger experiment used known synthetic semantics.

Phase 2 synthetic macro-F1 averaged 9 of 16 codes at each corruption rate.
Seven codes lacked verified positives. The UCI macro averages only
`OUTLET_NAME_ALIAS` at 1, 2, and 5 controlled positives. The per-code
support table lists the excluded codes and the audited all-code diagnostic.
[Phase 2 supported-code audit](phase2_validation.md#phase-3-audit-of-the-phase-2-benchmark)

## Verification and local outputs

The independent verifier uses the original intake, the staged candidate,
source policy declarations, and the effective patch ledger. It checks
observed text and lossless typed shadows with separate parsers and compares
exact decimal totals per table, source, field and currency. The residual
tolerance is 0.01 in that bucket's units. An independently confirmed,
audited soft duplicate can explain a change. Raw rows stay in the
candidate ledger. Unparseable amounts stay open for review. Use
`--complete-item-ledger` only when gross orders and item line totals are
comparable for a complete supplied ledger. Use `--settlement-grain` for a
confirmed payout or line feed.

Expected completeness and observed validity coordinates are anchored to
the intake schema. Estimates stay separate. Consistency uses defined
cross-field checks and available parent tables. Uniqueness uses a fixed
count of intake orders with an identifier. Confirmed extra retained
records affect the numerator, while suspected cases stay in the issue
list. A zero denominator is reported as N/A. Q renormalizes weights over
applicable dimensions. For the fixture, there are no applicable
consistency checks.

The loop stores at most five rounds and stops after two consecutive
rounds with insufficient improvement. A drop in blockers can count as
progress when Q holds. Every rollback restores a content-addressed
snapshot and keeps the attempted entries in the audit. A failing gate
blocks publication at any Q. Verified publication requires Q of at
least 0.95 and zero blockers.

Each run writes `candidate.sqlite`, `report.json` with the blueprint's
eight sections, `audit.csv`, `unresolved.json` and verdict-labelled
retained tables. The CSV exports guard formula-like text for spreadsheet
viewing. A VERIFIED run also writes `master/master.sqlite` and
`master/versions/<snapshot>/` with Parquet tables. The SQLite index records
each Parquet hash. Master rows and version records are append-only.

## Review

Use the stable IDs under `7_review_queue.open` in the prior `report.json`.
Save a local JSON list of decisions. Use `approve` for the suggested value,
`reject` to leave the underlying issue open, or `edit` with a `value`.
For example, an operator can confirm an ambiguous date by providing one
of the source text's calendar-valid ISO interpretations.

```json
[
  {"id": "<review ID>", "decision": "edit", "value": "2026-04-03"}
]
```

```sh
python -m src.loop tests/fixtures/pos_mg_road.csv --decisions data/phase5/decisions.json --output data/phase5/fixture-reviewed
```

Review replays the same input with the same worker settings into a new
output directory. Edits use the same transactional writer and independent
gates as automated proposals. A confirmed date goes into a typed shadow
and preserves the observed text. Unknown review IDs fail closed.

## Fixture result

The default worker release yields **PARTIAL** after 3 rounds. Q moves from
0.947917 to 0.958333. The hard gates all pass. There are four unresolved
ambiguous date cells and one unconfirmed header mapping. The 4 proposals
reconcile as 4 applied, 0 review, and 0 rejected. P1001 and P1004 remain
distinct. The financial residual is zero both for the explicit INR 600
and the 4,400 in unspecified source units. The partial run publishes no
master. A separate automated review test supplies all four explicit date
interpretations and confirms the header, producing a verified result
through the same gates.

Synthetic test and Mendeley data remain reserved. Frontend work and
final-testing evaluation are outside Phase 5.
