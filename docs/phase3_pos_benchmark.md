# Phase 3 expanded POS benchmark

The Bread Basket is an independent bakery transaction-line export from
Edinburgh. Kaggle records version 1 as **CC0**. The export contains 20,507
item lines across 9,465 numbered receipts. It records the item and local
minute timestamp for each line. The source describes online bakery orders.
It does not provide price, currency, status, delivery duration, refunds,
or payouts. [Publisher dataset and license](https://www.kaggle.com/datasets/mittalvasu95/the-bread-basket)

The import pins the source SHA-256, preserves every original item line,
and splits by complete chronological weeks and whole receipts. It
produces 14,288 item lines across 6,717 receipts for fitting, 2,700 item
lines across 1,161 receipts for calibration, and 3,519 item lines across
1,587 receipts for validation. W2 uses the observed day-first timestamp
with its source format documented, and preserves minute precision.
W5 receives distinct-numbered, nearby-receipt controls. The new source
contributes no verified real duplicate positives.

The expanded synthetic dataset uses 420 independently generated site
groups, 460 base orders per outlet, a new seed, and a new outlet and site
ID range. It supplies the financial and operational cases absent from
the bakery export. Chicago and UCI continue to provide outlet examples.
Chicago matches use source-key proxy labels from an inspection registry.
The corpus mixes multiple record grains, and fitting feature rows are
counted once per worker design matrix, independently of how many
candidates learn on that matrix. The earlier 250,000/150,000 source-row
mix was expanded on the synthetic side to close the fitting-feature gap.

The run uses the existing three algorithm families per worker. W2
additionally compares ReLU, tanh and logistic activations within the
MLP family, for 26 candidate runs plus eight rules baselines. The
candidate metrics apply the same safety constraints and development
partitions for each worker. The synthetic final test partition and
Mendeley are outside this run. Candidate artifacts are experimental.
This benchmark preceded the qualified worker release. See the
[release and verification notes](phase5_verification.md) for the later rerun.

## Reproduce the dataset and benchmark

The pinned bakery CSV is already present at
`data/raw/kaggle-bread-basket-v1/bread-basket.csv`. The Chicago and UCI
development partitions from the earlier experiment are reused. Use new
output directories for an independent reproduction.

```sh
python -m training.generate --output data/synthetic-scale-pos --site-groups 420 --orders-per-outlet 460 --site-offset 1000 --seed 20260415 --split-seed 20260416 --corruption-seed 20260417 --rates 10 --development-only
python -m training.real_pos --config config/training_pos_400k.yaml
LOKY_MAX_CPU_COUNT=1 python -m training.freeze --scale-config config/training_pos_400k.yaml --output data/phase3/pos-400k
python -m pytest -q
```

The benchmark module retains its historical name. The command writes a
development report and candidate artifacts without updating the runtime
model registry.

## Observed fitting counts and runtime

The benchmark fit **421,955 feature rows across the eight worker matrices**.
The real bakery supplied 9,629 W2 fitting feature rows through 6,717 source
receipts, plus 3,570 W5 distinct-receipt controls. The remaining growth
came mainly from the additional synthetic outlet groups, not from a large
bakery POS export. Chicago inspections remain outlet proxy data.

All 24 algorithm families ran, with 26 measured candidate runs and eight
rules baselines. Total elapsed time on this computer was **100.32 seconds**,
including **48.75 seconds** of preparation. The full
[benchmark JSON](../experiments/phase3-pos-400k.json) records all runs,
thresholds, support, repair and flag metrics, coverage, damage, timing,
peak traced allocations, and the provisional tie-breaks.

| Worker | Fitting rows | Provisional candidate | Primary metric | Rules | Candidate | Worker sweep s |
|---|---:|---|---|---:|---:|---:|
| W1 | 174,422 | logistic regression | mapping macro f1 | 1.0000 | 1.0000 | 10.20 |
| W2 | 27,415 | logistic regression | exact conversion accuracy | 1.0000 | 1.0000 | 7.74 |
| W3 | 16,085 | hist gradient boosting | normalized mae | 0.5027 | 0.5019 | 1.51 |
| W4 | 42,556 | linear svm | repair f1 | 1.0000 | 1.0000 | 2.09 |
| W5 | 40,512 | logistic regression | repair f1 | 0.9355 | 0.9355 | 5.32 |
| W6 | 94,283 | logistic regression | repair f1 | 1.0000 | 1.0000 | 9.74 |
| W7 | 5,000 | local outlier factor | pr auc | 0.9640 | 0.9976 | 12.30 |
| W8 | 21,682 | logistic regression | top1 accuracy | 0.9295 | 0.9295 | 2.47 |

The bakery validation subset had 1,587 timestamp conversions and 755
distinct-receipt controls. Every W2 candidate converted all 1,587 correctly
with the documented source format. W5 emitted zero duplicate proposals
for the 755 controls. These bakery controls have no reviewed duplicate
positives, so bakery duplicate recall is unmeasured.

W7's provisional LOF leader flagged all 168 labelled genuine synthetic
spikes. It makes flag-only proposals. This result makes preservation and
review workload important when considering its operating threshold.
W3's leading normalized MAE was only slightly below the fitting-median
baseline, and W1 validation included eight changed headers. These
benchmarks support further comparison before promotion.
