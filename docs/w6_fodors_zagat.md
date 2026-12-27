# W6 outlet matching on Fodors–Zagat

The supplied ICPSR archive contains raw listing columns `subject_id`,
`name`, `addr`, `city`, `phone`, and `type` and pair columns
`source_id`, `target_id`, and `matching`. The source and licence status
are documented in [data sources](data_sources.md#fodorszagat-outlet-matching).

## Locked outlet-disjoint split

Seed `20260419` assigned whole connected components in 60/20/20
proportions. A positive pair or equal normalized nonblank name joined
its records before shuffling. Names were case-folded and tokenized
after stripping combining accents. The saved split includes 864 records
and 746 components. Each pair went into its endpoints' split if both
endpoints had the same assignment. The remaining 314 pairs were all
negatives and were dropped before fitting.

| Split | Groups | Records | Supplied pairs kept | Positive | Negative |
|---|---:|---:|---:|---:|---:|
| Train | 448 | 521 | 271 | 71 | 200 |
| Validation | 149 | 168 | 34 | 18 | 16 |
| Test | 149 | 175 | 47 | 23 | 24 |

For validation and test separately, blocking admitted pairs with the same
normalized ten-digit phone, or the same normalized city and either a common
name token of at least four characters or the same street number. Unlisted
candidate pairs count as negatives **under the assumption that the supplied
match list is complete**. Validation blocking retained all 18 labelled
positives and test blocking retained 22 of 23. Test recall within the
blocked candidate set was 100% for the selected model. Including the pair
lost at blocking, recall was 22/23 (95.65%).

## Selection and safety

The adapter used the frozen W6 name and address edit similarity and
case-folded city equality. IDs and labels are used for lookup, grouping,
or supervision. They are excluded from the model inputs. The precomputed
feature ZIP was unused. Phone was a blocking field. The current model
retained its original weights and threshold; the adapter passed constant
zeros in the registry and ID positions. Its published Phase 3 synthetic
score used its original registry-aware features. The two new models
select only the name, address, and city slots even when the runtime
supplies the full W6 vector.

Both logistic candidates used training-only scaling and equal total
weight per source and class. Thresholds were selected on validation.
Auto-apply required point precision of at least 0.95 on both Fodors
views, precision of at least 0.95 on guarded synthetic validation and
zero guarded synthetic false links. The runtime's existing hard
cannot-link rule stayed in place. Fodors–Zagat supplies no verified
shared registry, so its pair scores are offline match suggestions rather
than executable outlet links.

| Model | Threshold | Supplied P / R / F1 | Blocked P / R / F1 | Guarded synthetic P / R |
|---|---:|---|---|---|
| Prior frozen W6 | 0.950000 | N/A / 0 / 0 | N/A / 0 / 0 | N/A / 0 |
| Fodors train only | 0.430932 | .9474 / 1 / .9730 | .9000 / 1 / .9474 | 1 / .9000 |
| Synthetic + Fodors train | 0.705714 | .9474 / 1 / .9730 | .9474 / 1 / .9730 | 1 / .0037 |

The combined candidate had the highest minimum precision across
the two Fodors views at meaningful coverage. Both retrained candidates
missed the 0.95 Fodors gate. The selected threshold found only 31 of
8,400 guarded synthetic positives and no false synthetic links. Its
guarded precision was 100% (95% Wilson interval 88.97–100%).
The experimental selection was review-only and had a substantial
synthetic recall trade-off.

## Once-scored test results

| View | Model | Pairs (positive/negative) | Precision (95% Wilson CI) | Recall | F1 | False matches |
|---|---|---|---|---:|---:|---:|
| Supplied | Prior W6 | 47 (23/24) | N/A | 0% | 0.000 | 0 |
| Supplied | Selected | 47 (23/24) | 92.00% (75.03–97.78%) | 100% | 0.958 | 2 |
| Blocked | Prior W6 | 37 (22/15) | N/A | 0% | 0.000 | 0 |
| Blocked | Selected | 37 (22/15) | 84.62% (66.47–93.85%) | 100% | 0.917 | 4 |

Precision is undefined when there are no proposed matches. Wilson
intervals describe pair-level uncertainty and do not account for
correlated pairs sharing a listing. The false matches in this table
are offline predictions. The runtime cannot-link check permitted no
merges on the Fodors records. Neither model nor threshold was tuned after
test scoring. These are US restaurant listings. The results provide no
accuracy evidence for Indian data or orders.

## Post-test runtime decision

After the test was scored, the pipeline restored the previous frozen W6
artifact, `models/slm/w6-ca5c1c71caf90663.joblib`, at its original
threshold of **0.95** and set it to **review-only**. The decision was
based on the experimental model's guarded synthetic validation recall
of **31/8,400**. The hard cannot-link rule still governs runtime
proposals. The Fodors–Zagat model remains a separate experimental
artifact at `data/external/fodors_zagat/w6/synthetic_and_fodors_train.joblib`.
The pipeline loads only the restored artifact. The original benchmark's
models, thresholds, and reported results were preserved, and the test
split was scored once.

## Commands and artifacts

The locked split, seed, artifacts and test receipt are under
`data/external/fodors_zagat/`. The aggregate [experiment report](../experiments/w6-fodors-zagat.json)
records fingerprints, precision intervals, support and confusion counts.
The [model registry](../config/model_registry.yaml) records the restored
runtime model and the experimental selection with its artifact hashes.
The synthetic test and Mendeley inputs were outside this experiment.

Historical commands used for the original experiment from an active
pinned Python environment:

```sh
python -m training.fodors_zagat --output data/external/fodors_zagat/split
python -m training.benchmark_w6_fodors develop
python -m training.benchmark_w6_fodors test
python -m training.benchmark_w6_fodors publish
python -m pytest -q
```

The test command refuses to re-score the same frozen run. Use its saved
`results.json` to inspect the completed test.
