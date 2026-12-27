# Phase 3 worker validation

All eight specialist families run locally on CPU. Workers consume a task
and a read-only snapshot, returning `Patch` proposals. A later phase owns
application and independent verification. The [registry](../config/model_registry.yaml)
is pending. All Joblib artifacts from this run are development candidates
and are ignored by Git. The earlier runtime release was withdrawn, and its
files were archived under the ignored local `data/` directory.

## Protocol

- All candidates use the same cases per worker from the synthetic 10% development
  scenario. W6 adds the verified UCI restaurant-place pairs. W1, W2, W4 and
  W8 augment only the training partition. Model fitting, Platt calibration
  where supported, MLP early stopping, and confidence thresholds use
  disjoint training outlet/source groups. The validation partition ranks
  the candidate families provisionally. The synthetic test partition and Mendeley are held
  for final evaluation.
- The baselines use deterministic rules. W3 uses the fitting partition's
  median delivery duration, and W7 uses the cohort rules. W2 exact accuracy
  includes correct abstention for ambiguous dates. W3 repair precision and
  recall count estimates within ten minutes and normalized MAE uses the
  fitting partition's duration IQR. W7 reports trapezoidal PR-AUC and also
  records average precision, flag precision and flag recall in the JSON.
  Its damage rate is zero because it proposes only flags.
- Precision and recall are measured after the same safety checks for each
  candidate. Coverage is the share of labelled issue cases offered an action.
  Damage is the share of clean controls offered an incorrect data change.
  Candidate and decision coverage are also recorded in the JSON. W5/W6
  require at least 0.95 validation precision for a non-review-only release.
- The W2 MLP family has three activation runs. The remaining algorithm
  families use one hyperparameter setting apiece. Within 0.01 of the best
  eligible primary score, the selection uses median validation runtime
  rounded to milliseconds, then peak traced memory rounded to KiB, then
  blueprint order. The report gives the tied candidates. Timings include
  Python allocation tracing. Peak memory measures traced allocations per
  run, including traced NumPy allocations, and does not measure full
  process RSS or all allocations made by native libraries.

## Results

Bold entries show the provisional leader of this initial run.
Full support, thresholds, coverage, conditional precision and recall,
fitting and prediction timing, and UCI-only W6 metrics are in the
[machine-readable benchmark](../experiments/phase3-workers.json).

### W1 · mapping macro f1

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 122 / 1 | 0.000 | 0.4 | 149.7 |
| **logistic regression** | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 122 / 1 | 0.146 | 2.8 | 1832.5 |
| random forest | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 122 / 1 | 0.289 | 5.8 | 3374.9 |
| gradient boosting | 0.925 | 1.000 | 1.000 | 0.000 | 1.000 | 122 / 1 | 0.192 | 3.1 | 2287.2 |

### W2 · exact conversion accuracy

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 463 / 132 | 0.000 | 0.9 | 79.2 |
| **logistic regression** | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 463 / 132 | 0.040 | 2.1 | 350.8 |
| random forest | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 463 / 132 | 0.170 | 4.7 | 715.1 |
| mlp (relu) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 463 / 132 | 0.230 | 2.2 | 624.0 |
| mlp (tanh) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 463 / 132 | 0.210 | 2.2 | 641.0 |
| mlp (logistic) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 463 / 132 | 0.460 | 2.2 | 576.0 |

### W3 · normalized mae

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0.581 | 0.411 | 0.379 | 0.000 | 0.923 | 369 / 195 | 0.000 | 0.4 | 60.4 |
| **knn regression** | 0.589 | 0.378 | 0.349 | 0.000 | 0.923 | 369 / 195 | 0.004 | 1.8 | 219.3 |
| random forest regression | 0.603 | 0.378 | 0.349 | 0.000 | 0.923 | 369 / 195 | 0.122 | 3.8 | 151.7 |
| hist gradient boosting | 0.610 | 0.389 | 0.359 | 0.000 | 0.923 | 369 / 195 | 0.079 | 1.9 | 490.0 |

### W4 · repair f1

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 255 / 62 | 0.000 | 0.7 | 48.3 |
| logistic regression | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 255 / 62 | 0.036 | 2.6 | 632.2 |
| **linear svm** | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 255 / 62 | 0.032 | 2.5 | 607.6 |
| random forest | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 255 / 62 | 0.169 | 5.3 | 1564.0 |

### W5 · repair f1

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0.964 | 1.000 | 0.930 | 0.000 | 0.930 | 404 / 388 | 0.000 | 1.0 | 76.8 |
| **logistic regression** | 0.964 | 1.000 | 0.930 | 0.000 | 0.930 | 404 / 388 | 0.052 | 2.3 | 202.3 |
| random forest | 0.964 | 1.000 | 0.930 | 0.000 | 0.930 | 404 / 388 | 0.178 | 4.9 | 533.3 |
| gradient boosting | 0.964 | 1.000 | 0.930 | 0.000 | 0.930 | 404 / 388 | 0.082 | 2.4 | 266.9 |

### W6 · repair f1

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 226 / 224 | 0.000 | 0.6 | 42.7 |
| **logistic regression** | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 226 / 224 | 0.030 | 1.4 | 138.6 |
| random forest | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 226 / 224 | 0.157 | 3.9 | 377.3 |
| gradient boosting | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 226 / 224 | 0.055 | 1.6 | 184.0 |

### W7 · pr auc

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0.963 | 0.925 | 1.000 | 0.000 | 1.000 | 506 / 62 | 0.000 | 1.2 | 103.2 |
| isolation forest | 0.705 | 0.958 | 0.742 | 0.000 | 0.742 | 506 / 62 | 0.331 | 6.8 | 545.0 |
| local outlier factor | 1.000 | 0.939 | 1.000 | 0.000 | 1.000 | 506 / 62 | 0.138 | 3.5 | 911.5 |
| **one class svm** | 0.999 | 1.000 | 0.952 | 0.000 | 0.952 | 506 / 62 | 0.136 | 2.9 | 294.9 |

### W8 · top1 accuracy

| Candidate | Primary | P | R | Damage | Coverage | Cases / positives | Fit + threshold s | Validation ms | Peak traced KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rules | 0.750 | 1.000 | 0.750 | 0.000 | 0.750 | 200 / 12 | 0.000 | 0.5 | 37.8 |
| **logistic regression** | 0.750 | 1.000 | 0.750 | 0.000 | 0.750 | 200 / 12 | 0.029 | 1.3 | 148.9 |
| random forest | 0.750 | 1.000 | 0.750 | 0.000 | 0.750 | 200 / 12 | 0.157 | 3.9 | 391.7 |
| gradient boosting | 0.750 | 1.000 | 0.750 | 0.000 | 0.750 | 200 / 12 | 0.055 | 1.5 | 191.6 |

## Limits of the validation

- W1 includes only one changed header in validation. W2 and W4 contain
  highly regular format and dictionary cases. Their perfect scores
  measure the supported templates.
- W3's KNN normalized MAE is 0.589. The training-median baseline is lower
  at 0.581. The learned worker remains limited to the duration estimate
  shadow, with a calibration residual p90 of 21.48 minutes.
- W5 and W6 both attained precision 1.0 on these validation cases. W6
  had 224 verified positives and two labelled negatives. All 24 UCI
  validation links were positive controls with a shared documented
  place ID. These observations do not estimate real-world false-merge
  risk across independent outlet directories.
- W7's selected One-Class SVM flagged 59 of 62 injected anomalies and
  zero of four legitimate spikes at its threshold. W8 ranked the correct
  witness first on 9 of 12 labelled status conflicts and abstained where
  the time or source evidence was inadequate. Real repair accuracy still
  needs independently adjudicated labels.

## Standalone worker API

```python
from pathlib import Path

from src.contracts import Task
from src.detect import findings, make_issues
from src.profile import Profiler, read_sources
from src.workers import prepare_snapshot
from src.workers.w2_format import FormatWorker

sources = read_sources(Path("tests/fixtures/pos_mg_road.csv"))
profiler = Profiler()
issues = make_issues("pos-demo", findings(profiler.build(sources).candidates, None, "rules"),
                     profiler.settings)
snapshot = prepare_snapshot("pos-demo", sources, issues)
task = Task(task_id="format-demo", worker_id="W2", snapshot=snapshot.id,
            issue_ids=[issue.id for issue in issues], depends_on=[])
proposals = FormatWorker(profiler.settings).predict(task, snapshot)
```
