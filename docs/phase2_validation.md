# Phase 2 detection validation

The detector uses independent binary logistic regressions over a shared
feature layout. Features cover lexical shape, relative frequency, column
type and parse rates, rule indicators, robust within-batch deviations,
and source context such as worksheet type and whether a currency was
declared. Exact provenance IDs, filenames, scenario rates, manifests, and
gold records stay outside the feature vectors. Business-key equality and
whether two observations came from independent sources are relationship
signals. Synthetic examples from the same outlet/source group stay in
one cross-validation fold across corruption rates. UCI groups also stay
intact. The fixed rules and upload-local descriptive statistics supply
context. Only training groups contribute to coefficients and three-fold
out-of-fold threshold selection.

The eight codes left rules-only are `SCHEMA_HEADER_ALIAS`,
`SCHEMA_UNRESOLVED_GRAIN`, `FORMAT_INVALID_DATE`,
`FORMAT_INVALID_NUMBER`, `SEMANTIC_RATING_RANGE`,
`SEMANTIC_NEGATIVE_QUANTITY`, `OUTLET_FOREIGN_KEY`, and
`LINK_FOREIGN_KEY`. Header aliases had three positive training examples
across two groups. The other seven had zero labeled positives in the
training benchmark.

## Scoring

- A header alias counts once per source column. Scalar issues count per
  cell. Duplicates and status conflicts count per pair. The duplicate
  positives include the published synthetic overlap and replay labels.
  A replay copies the already-corrupted observation, so it inherits
  verified cell labels and status conflicts. Known legitimate spike
  observations and their replay copies are counted separately from
  corruption errors.
- Macro-F1 averages issue codes with positive support at that rate.
  The report also records family macro-F1, per-code and per-family
  precision, recall, F1, support and false positives. A code with zero
  support can contribute false positives even though it has no macro-F1
  weight.
- UCI validation uses small controlled outlet-name variants at its
  verified place-ID links. The preparation projects a known restaurant
  name into a cuisine observation and optionally alters it. Clean examples
  at these coordinates are verified equal-name controls, with no claim
  about unrelated native fields. Cases outside this scope stay unscored.
  UCI has no assumed locale or currency defaults.
- Runtime is measured separately per scenario. Totals include source
  preparation and profiling plus the selected detector's prediction and
  result collection. Each mode is assigned the same measured profiling
  time for a scenario. Training time and artifact loading are outside
  these validation runtimes.

## Observed results

The [JSON report](../experiments/phase2-validation.json) contains the full
per-code and per-family results. The table shows validation macro-F1.

| Validation dataset | Corruption | Rules | ML | Hybrid | Hybrid false positives |
|---|---:|---:|---:|---:|---:|
| Synthetic | 5% | 0.9935 | 0.8889 | 0.9935 | 4 |
| Synthetic | 10% | 0.9801 | 0.8889 | 0.9959 | 5 |
| Synthetic | 20% | 0.9862 | 0.8889 | 0.9981 | 5 |
| UCI controlled variants | 5% | 0.0000 | 1.0000 | 1.0000 | 0 |
| UCI controlled variants | 10% | 1.0000 | 1.0000 | 1.0000 | 0 |
| UCI controlled variants | 20% | 0.7500 | 1.0000 | 1.0000 | 0 |

The weakest supported synthetic hybrid code was `ANOMALY_AMOUNT_SPIKE`,
with F1 of 0.9412, 0.9635, and 0.9829. Accepted legitimate observations
were flagged for review in 5/5, 4/4, and 4/4 cases, including eligible
replays. The UCI cases had 1, 2, and 5 edited positives. These small
counts measure controlled changes at verified links. Natural UCI error
metrics would need independent adjudication. The protected synthetic
test split and Mendeley evaluation are outside this report.

Cross-source detection uses conservative stable-key blocking and only
flags foreign keys when the parent table is supplied. Very large
duplicate blocks expose their members and bound pair comparisons. The
outlier rule covers gross amounts in comparable outlet, channel, currency
and source groups with enough input rows. Ambiguous dates remain in source
form, and anomaly flags require review.

## Phase 3 audit of the Phase 2 benchmark

The supported-code macro covers **9 of 16 codes** at every synthetic rate.
UCI covers **1 of 16**, with independently verified links used to construct
controlled name variants. Support counts are per labelled evaluation event.

| Issue code | Synthetic 5% | Synthetic 10% | Synthetic 20% | UCI 5% | UCI 10% | UCI 20% |
|---|---:|---:|---:|---:|---:|---:|
| SCHEMA_HEADER_ALIAS | 1 | 1 | 1 | — | — | — |
| FORMAT_CURRENCY_TEXT | 67 | 154 | 312 | — | — | — |
| FORMAT_AMBIGUOUS_DATE | 70 | 141 | 316 | — | — | — |
| MISSING_DELIVERY_MINUTES | 103 | 211 | 469 | — | — | — |
| SEMANTIC_STATUS_TYPO | 31 | 67 | 124 | — | — | — |
| DUPLICATE_EXPORT_ROW | 304 | 407 | 609 | — | — | — |
| OUTLET_NAME_ALIAS | 10 | 20 | 40 | 1 | 2 | 5 |
| ANOMALY_AMOUNT_SPIKE | 32 | 66 | 144 | — | — | — |
| CONFLICT_ORDER_STATUS | 6 | 12 | 31 | — | — | — |
| SCHEMA_UNRESOLVED_GRAIN | 0 | 0 | 0 | — | — | — |
| FORMAT_INVALID_DATE | 0 | 0 | 0 | — | — | — |
| FORMAT_INVALID_NUMBER | 0 | 0 | 0 | — | — | — |
| SEMANTIC_RATING_RANGE | 0 | 0 | 0 | — | — | — |
| SEMANTIC_NEGATIVE_QUANTITY | 0 | 0 | 0 | — | — | — |
| OUTLET_FOREIGN_KEY | 0 | 0 | 0 | — | — | — |
| LINK_FOREIGN_KEY | 0 | 0 | 0 | — | — | — |

A zero denotes no labelled positives in the synthetic generator's benchmark.
A dash denotes a code outside the verified scope of UCI. The report now marks
recall and F1 undefined when positive support is absent and identifies the
reason for each exclusion. It also publishes an explicit fixed-denominator
zero-fill diagnostic. This diagnostic gives synthetic hybrid values of
**0.5588, 0.5602, and 0.5614**. The UCI value is **0.0625** at each rate.
Zero filling measures demonstrated taxonomy coverage as well as supported
performance. The supported-code scores in the preceding table reproduce.

Group isolation, provenance-free feature vectors, and label joins after
profiling protect the benchmark from direct train/validation label leakage.
There is nevertheless a strong shortcut from the shared scenario generator.
The currency prefix, ambiguous slash pattern, blank delivery value,
`delivrd` spelling, large amount multiplier, and outlet-name edits often
expose the injected error directly. Repeat orders share stable keys, and
the UCI feature view starts with a verified copied reference name. The
learned detector also sees rule indicators, so the ML-only
comparison measures a rule-informed classifier.

A grouped retraining ablation removes the direct rule-hit feature and the
four rule-specific signals while retaining general lexical and column
features. Synthetic ML-only macro-F1 moves from **0.8889 at each rate**
to **0.5534, 0.6139, and 0.6754**. UCI moves to **0.6667, 0.5000, and 0.8000**.
This measures dependence on engineered signals on the same validation
partitions. It does not establish natural-error generalization.

```sh
python -m training.benchmark --audit --model models/detector.json --output experiments/phase2-validation.json
```
