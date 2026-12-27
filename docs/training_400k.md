# Expanded IntentClean training plan

The 250,000 synthetic / 150,000 real mix is useful as a **source-corpus target**.
A fitting feature row is an eligible case or candidate comparison that an
estimator actually receives. It may consume several source records, and one
source record can support several workers. Repeat exports and inspection
visits are observations, and do not represent new entities.

## Prepared data

| Source | Fitting-source rows | Calibration-source rows | Validation-source rows |
|---|---:|---:|---:|
| Synthetic restaurant tables | 255,760 | 63,789 | 106,449 |
| Chicago restaurant inspections | 156,570 | 28,310 | 32,577 |
| Total | 412,330 | 92,099 | 139,026 |

The synthetic generator created 150 site groups and 460 base orders per
outlet. Development files cover 90 training groups and 30 validation
groups. Of the 90 training groups, 72 are for fitting and 18 are reserved
for calibration. The fitting corpus includes **66,240 base orders**,
132,424 order-item rows, 42,912 settlement rows, 6,624 overlapping order
exports, and 7,560 listing and registry rows. The source count includes
all these tables. The current Phase 3 case builder reads order, listing,
and registry sources. Item and settlement records are included in the
prepared corpus for future worker cases.

The real snapshot is restricted to the City of Chicago's Restaurant
facility type, with inspection dates before 25 December 2026. It contains
217,457 inspection observations. Local preparation uses license and
normalized establishment name/address groups to keep related observations
together. This dataset supports W6 outlet identity work. The 156,570 real
fitting-source rows produced 73,812 source-key-based W6 cases from 88,537
distinct inspection observations. These are proxy labels, not manually
verified matches. The real inspection dataset supplies no restaurant
receipts, refunds, settlement details, or delivery times.
[City source and field descriptions](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5)
· [City data portal terms guidance](https://data.cityofchicago.org/stories/s/Data-Portal-FAQ/iy9c-7e89)

This project uses records drawn from and modified from the City of Chicago's
official data. The City provides the dataset as-is and makes no claims about
the accuracy, completeness, or currency of derived files. The staged CSVs
retain the source columns selected for this project, add group IDs, and
exclude the source's free-text violations field. The source snapshot
digest is pinned in the training profile.
[City disclaimer and data reuse guidance](https://webapps1.chicago.gov/ChicagoTif/disclaimer.html)

## Fitting capacity and timing

The prepared split supplies **212,195 fitting feature rows across the eight
workers**, a shortfall of **187,805** against a 400,000 feature-row target.
The total includes distinct model candidate comparisons and a 5,000-row
normal-training cap for W7. It is neither the count of unique source
records used nor a per-model target. The training profile checks the
minimum before starting a full sweep.

| Worker | Actual fitting feature rows | Estimated sweep time |
|---|---:|---:|
| W1 Schema | 62,168 | 10–19 s |
| W2 Format | 9,839 | 17–33 s |
| W3 Missing values | 5,716 | 2–7 s |
| W4 Categories | 27,236 | 4–7 s |
| W5 Duplicates | 13,374 | 6–12 s |
| W6 Outlet matching | 81,153 | 35–72 s |
| W7 Anomalies | 5,000 | 6–24 s |
| W8 Conflicts | 7,709 | 3–6 s |

The [capacity report](../experiments/training-400k-capacity.json) records
one measured pilot run for each of the 26 variants, using up to 1,200 cases
per worker partition. It measured 17.8 seconds for full case preparation.
Pilot timings were extrapolated by fitting and evaluation sizes, with
larger multipliers for algorithms with less favorable scaling. The
prepared mix is estimated at **1 minute 41 seconds to 3 minutes 17 seconds**
for one CPU sweep, including case preparation. These are planning estimates,
not a timed full run. They exclude download, manual labels, extra tuning,
and final testing. A future 400,000-feature run needs another pilot on the
actual worker mix. No active worker model release was written.

The balanced next input is an independent permissioned POS export with
receipt and item keys, timestamps, store IDs, and actual order status,
refunds, settlement, and delivery fields where available. Those fields
support workers W2, W3, W5, W7 and W8 directly. Inspection rows increase
outlet coverage but cannot close those tasks' label gaps. Synthetic rows
can expand those tasks with realistic distinct-order, missing-duration,
and conflict cases, keeping group-disjoint validation. The original
synthetic test partition and Mendeley remain reserved.

## Reproduce from local source files

The prepared local directories are `data/synthetic-scale/` and
`data/development/chicago-restaurants/`.

```sh
python -m training.generate --output data/synthetic-scale --site-groups 150 --orders-per-outlet 460 --seed 20260411 --split-seed 20260412 --corruption-seed 20260413 --rates 10 --development-only
python -m training.real_inspections --config config/training_400k.yaml
python -m training.capacity --config config/training_400k.yaml --pilot-cases 1200
```

The raw Chicago file is already staged locally. It can be acquired from
the City's official portal using the date and facility filters above,
with columns `inspection_id,dba_name,aka_name,license_,facility_type,risk,address,city,state,zip,inspection_date,inspection_type,results`
ordered by `inspection_id`. For the same dataset vintage, compare with
the pinned hash in the training profile. The preparation commands expect
fresh output directories. Training and preparation use local files.
