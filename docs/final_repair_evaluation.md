# Final evaluation before frontend work

The frozen release ran on the original synthetic test groups, site-03
and site-08, at 5%, 10%, and 20% corruption. The scaled W3/W6 development
corpus only contains train and validation data. All three runs used the
normal verification command and fixed taxonomy router. The synthetic
settlement feed was declared as payout grain. No model, threshold,
router, safety gate, or input data changed for the evaluation. The
separate Phase 2 detector was not scored here. These are end-to-end
repair metrics for the current production path, whose profiler uses rules.

## Baseline retained results

| Corruption | Input rows | Verdict | Correct repairs / gold obligations | Repair precision | Repair recall | Damage to clean cells | False merges |
|---|---:|---|---:|---|---:|---:|---:|
| 5% | 7,788 | REJECTED | 0 / 619 | Undefined | 0% | 0 / 69,672 | 0 |
| 10% | 7,888 | REJECTED | 0 / 1,059 | Undefined | 0% | 0 / 69,359 | 0 |
| 20% | 8,088 | REJECTED | 0 / 2,026 | Undefined | 0% | 0 / 68,735 | 0 |

All runs parsed every input row and passed raw SHA-256, row accounting,
protected fields, and financial residual gates. All failed the grain
and outlet integrity gate. The pipeline rolled back each staged
candidate and wrote no verified master.

Precision is undefined because there were zero retained repair attempts.
Zero damage and zero false merges describe the unchanged retained
snapshots. They provide no evidence that publication would have been
safe if the gate had accepted the candidates.

Gold obligations include injected scalar and header cases, corrupted
values inherited by generated replays, and one exclusion per known
extra duplicate observation. A validated typed shadow can satisfy a
format repair. Estimates, advisory anomaly flags, and proposals awaiting
review are not verified repairs. Missing observations and planted
anomalies remain in the recall denominator when their gold values were
unrestored. Damage uses original input cells initially matching clean
gold, excluding generated replay rows. An order or outlet link between
distinct gold identities is a false merge.

## Rejection diagnosis

Every reported foreign-key failure involved an order-items or settlements
`order_key` check with **multiple matching order parents** in the retained
candidate. The verifier currently groups ambiguous and absent parents
under the same `missing_foreign_key` diagnostic. The test deliberately
contains overlapping order exports and replay rows.

| Corruption | Retained child checks with multiple parents | Of those, checks still with multiple parents after the first staged round |
|---|---:|---:|
| 5% | 753 | 82 |
| 10% | 1,006 | 173 |
| 20% | 1,476 | 361 |

The failed rounds staged 271, 338 and 464 soft duplicate links respectively,
along with currency shadows and status replacements. Those changes were
rolled back. The remaining ambiguous parent joins are a release blocker.
A follow-up should distinguish absent from ambiguous parents and verify
canonical order resolution without weakening the integrity gate.

## Mendeley real POS

The pinned transaction export parsed all **53,820** rows with the documented
receipt and date header hints, with **zero quarantines**. All outlet/receipt
keys were unique within this raw export. The product reference had **96**
rows. The 50-row review template had **zero adjudicated labels**. Repair
precision, recall, damage, and false merges are therefore unavailable for
Mendeley. The intake results do not measure repair performance.

## Reproduce

The following commands ran from the repository root in the pinned Python
environment. Use new output directories when repeating the pipeline.

```sh
for rate in 05 10 20; do
  python -m src.loop data/synthetic/scenarios/"$rate"pct/test/data/*/*.csv \
    --settlement-grain payout --output data/final-evaluation/synthetic-"$rate"
done
python -m training.final_evaluation --output data/final-evaluation/metrics-recheck.json
python -m pytest -q
```

[Baseline results and fingerprints](../experiments/final-repair-evaluation.json).
Local candidate ledgers and per-run reports are under
`data/final-evaluation/`.

## Keyed replay fix and retest

The pipeline now stages verified equivalent observations against one stable
order representative. The replay rule requires the same order key, order
namespace, outlet, channel and external receipt ID, plus compatible
timestamps and observed values. The writer and verifier check the
evidence independently of the model score. An exact same-source replay
may retain the same unresolved date text, which stays open for review.
When one copy lacks delivery duration, the representative may retain
the only compatible observed duration. Conflicting observed durations,
amounts, timestamps and statuses still prevent the link. The canonical
row keeps the original order key, so children are never rekeyed.
The verifier distinguishes multiple parents from absent parents and
still requires one retained order for each applicable child key.

On the 10% synthetic development validation split, the first staged
candidate's ambiguous item and settlement parent checks dropped from
155 to 85. The count of staged, audited soft links rose from 345 to 374.
The overall job still rejected the remaining disagreements. Regression
tests also cover a three-copy order with both item and settlement children,
conflicting outlets or identities, status, time and amounts, and retention
of the only observed delivery duration.

| Corruption | Ambiguous child checks in first staged candidate, before → after | Staged soft links, before → after | Correct retained repairs / gold | Repair precision | Repair recall | Damage to clean cells | False merges |
|---|---:|---:|---:|---|---:|---:|---:|
| 5% | 82 → 46 | 271 → 284 | 0 / 619 | Undefined | 0% | 0 / 69,672 | 0 |
| 10% | 173 → 85 | 338 → 369 | 0 / 1,059 | Undefined | 0% | 0 / 69,359 | 0 |
| 20% | 361 → 153 | 464 → 550 | 0 / 2,026 | Undefined | 0% | 0 / 68,735 | 0 |

The reserved-test rerun still rejected all three jobs. The remaining
unresolved keys had conflicting observations, including status,
timestamps and amounts. The same hard gate rolled back the staged changes
and published no verified master. The zero retained damage and false merges
are rollback outcomes. The registry and model artifact hashes matched the
baseline. Since the baseline had already scored this split, the second
run measures a fix on the same holdout.

The Mendeley intake result also reproduced. All 53,820 rows parsed and
the review template still had zero adjudicated labels. All four repair
metrics remain unavailable there.

```sh
for rate in 05 10 20; do
  python -m src.loop data/synthetic/scenarios/"$rate"pct/test/data/*/*.csv \
    --settlement-grain payout --output data/final-evaluation-keyed-replays/synthetic-"$rate"
done
python -m training.final_evaluation --run-root data/final-evaluation-keyed-replays \
  --output data/final-evaluation-keyed-replays/metrics-recheck.json
python -m pytest -q
```

[Keyed replay retest results](../experiments/final-repair-evaluation-keyed-replays.json).

## Conflicting versions resolved by source evidence

The next rerun used the producer contracts already documented in the
synthetic generator and development protocol. These declare INR, the
generator's day-first slash timestamps, the primary orders feed as
authoritative for status, and the generator's item feed as complete for
the order keys it supplies. The pipeline receives these declarations
through its existing source-policy interface. The runner applies them
before opening any scoring labels. It uses no gold values, corruption
manifests, or chosen representatives during cleaning. These policies
apply to the synthetic sources only.

The frozen format and conflict workers resolve date and status
disagreements within their existing safety rules. For a gross disagreement,
the deterministic replay rule can choose an already observed order version
only if its gross matches the attested item sum in the same currency.
It checks unique line IDs, exact quantity-times-unit-price arithmetic,
and matching order identity, timestamp, and remaining facts. It preserves
both raw gross values and records the exclusion in financial
reconciliation. The single writer checks the evidence and the verifier
recomputes the line sum from the original snapshot. Multiple surviving
versions still fail the grain gate and appear in the review queue.
If the surviving order has a gross mismatch and no observed version
agrees with the ledger, the order goes to review and blocks publication.

On the 10% development split, this left zero unresolved parent versions.
All five hard gates passed, with **775 correct repairs out of 1,072**
gold obligations (100% precision and 72.29% recall), zero measured
damage and zero false merges. The outcome remained PARTIAL, including
56 gross mismatches requiring review. Regression tests cover missing
authority, inconsistent item arithmetic, contradictory status authorities,
and a ledger mismatch without a matching observed gross.

| Synthetic test corruption | Correct repairs / gold | Repair precision | Repair recall | Damage to clean cells | False merges |
|---|---:|---:|---:|---:|---:|
| 5% | 474 / 619 | 100% | 76.58% | 0 / 69,672 | 0 |
| 10% | 758 / 1,059 | 100% | 71.58% | 0 / 69,359 | 0 |
| 20% | 1,377 / 2,026 | 100% | 67.97% | 0 / 68,735 | 0 |

All five hard gates passed at each rate. Each run kept one parent per
order key and remained PARTIAL. Three, seven and thirteen gross
version exclusions respectively used the item ledger evidence. The
remaining 28, 56 and 113 attested gross mismatches, respectively, had
no matching retained observation and entered the review queue. No
verified master was published. Precision measures retained corrections
under these documented source contracts. The test groups were already
used in prior release checks, and this rerun is not independent evidence
of accuracy on live POS data.

The pinned Mendeley intake reproduced its 53,820 parsed transactions,
with no quarantines and no adjudicated labels in the review template.
Its repair precision, recall, damage rate and false merges remain
unmeasurable. The models and registry hashes match the previous run.
The regression suite passed **102 tests**.

Reproduce from the repository root with the pinned environment:

```sh
python -m training.run_source_evidence_evaluation validation --rates 10 \
  --run-root data/final-evaluation-source-evidence-dev-v2
python -m training.run_source_evidence_evaluation test \
  --run-root data/final-evaluation-source-evidence
python -m training.final_evaluation --run-root data/final-evaluation-source-evidence \
  --output experiments/final-repair-evaluation-source-evidence.json
python -m pytest -q
```

[Final source-evidence metrics](../experiments/final-repair-evaluation-source-evidence.json).
Per-run ledgers, review queues, and cleaned partial outputs are under
`data/final-evaluation-source-evidence/`.
