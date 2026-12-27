# Experimental W7 tuning and validation rerun

This run reuses the 26 candidate artifacts from the 421,955-fitting-row
development benchmark. It verifies their hashes, the feature versions, the
validation source hashes, and the W7 fitting/calibration partition hash.
W1–W6 and W8 retain their original thresholds. Their tie-breaks use the
original benchmark's measured latency and peak traced memory.

## W7 operating policy

The tuning uses **training-side calibration groups**. It searches each
distinct finite model score as a cutoff, keeping tied scores together.
The targets are at most **5% flags on labelled genuine spikes** and at
least **95% recall on injected amount spikes**. It first tries the score
alone. It also considers a minimum upward amount ratio relative to the
cohort median, computed from the model's existing
`(1 + amount) / (1 + cohort median)` feature. The alternatives are scored
on calibration flag F1 within the genuine-spike cap, with preference for
meeting the recall target and for a score-only policy on ties. The
rules baseline goes through the same comparison.

A third, source-scoped alternative requires an amount mismatch against
the independently supplied item totals. It applies only where the
source explicitly defines gross as the sum of a complete, same-currency
item ledger. This is declared for the synthetic benchmark. The
corroboration check comes from observed item rows, not the corruption
manifest. Duplicate line IDs, unreadable values and missing ledgers
leave the evidence unavailable. The ledger-gated policy abstains
when that evidence is unavailable. The score-only and score-plus-ratio
policies remain separately reported for settings without a complete
ledger.

Validation measures the selected calibration policies without changing
their cutoffs. The report retains original-threshold, retuned score-only,
score-plus-ratio and selected-policy metrics. Raw PR-AUC measures the score ranking before
the gate. Gated PR-AUC is recorded separately. The W7 recommendation
requires both operating targets on development validation, then ranks by
flag F1, genuine flags, raw PR-AUC, and measured latency.

The genuine and injected amount spikes are synthetic. The injected
spikes are often much larger than genuine ones in this scenario. The
synthetic corruption changes the reported gross independently of the
unchanged lines. A ratio floor can miss smaller errors, and an item
check can miss errors shared between an order and its line totals.
These scores do not establish a safe production cutoff. W7 remains a
flag-only worker.

```sh
LOKY_MAX_CPU_COUNT=1 python -m training.retune_w7
python -m pytest -q
```

The [validation report](../experiments/phase3-pos-w7-tuned.json) has all
candidate metrics, thresholds, and calibration decisions. The runtime
registry remains pending. Mendeley and the reserved synthetic test set
are outside this rerun.

## Observed results

The rerun completed in **51.68 seconds**, including 48.71 seconds to prepare
the same development cases. All 26 previously fitted variants were
revalidated. The calibration constraints were met by each model once it
could require an item-ledger mismatch. The LOF cutoff is **3.131343** on its
saved anomaly score.

| W7 policy | Genuine flags | Injected spikes detected | Flag precision |
|---|---:|---:|---:|
| Prior LOF threshold | 168 / 168 | 2,386 / 2,386 | 87.21% |
| LOF score retuned without ledger | 11 / 168 | 2,219 / 2,386 | 99.51% |
| One-Class SVM score retuned without ledger | 13 / 168 | 2,242 / 2,386 | 99.42% |
| Isolation Forest with ledger mismatch | 0 / 168 | 2,386 / 2,386 | 100% |
| LOF with ledger mismatch | 0 / 168 | 2,386 / 2,386 | 100% |
| One-Class SVM with ledger mismatch | 0 / 168 | 2,384 / 2,386 | 100% |
| Rules with ledger mismatch | 0 / 168 | 2,386 / 2,386 | 100% |

The ledger corroborated all 168 known genuine spikes. It disagreed on
2,386 records, exactly the injected amount-spike cases in this synthetic
scenario. For sources with this explicit complete-ledger contract, the
gated rules baseline matches the best learned policies on the validation
set. LOF is the strongest learned candidate by the comparison protocol.
The score-only policies failed the joint validation targets, so the
experiment has no recommended operating policy for missing item evidence.

| Worker | Recommended experimental candidate | Validation primary metric |
|---|---|---:|
| W1 | Logistic regression | 1.000 mapping macro-F1 |
| W2 | Logistic regression | 1.000 exact conversion accuracy |
| W3 | Histogram gradient boosting | 0.5019 normalized MAE |
| W4 | Linear SVM | 1.000 repair F1 |
| W5 | Logistic regression | 0.9355 repair F1 |
| W6 | Logistic regression | 1.000 repair F1 |
| W7 | LOF with item-ledger mismatch | 1.000 flag F1 |
| W8 | Logistic regression | 0.9295 top-1 accuracy |

W1's validation split contains eight altered headers. W2 and W4 remain
tied with the rules baselines on the observed cases.
W3 is only marginally ahead of the median baseline (0.5027 normalized MAE).
W5 and W6 cleared their 0.95 precision gate in this development evaluation.
None of these choices is a model promotion.
