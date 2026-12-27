# Data sources and evaluation

IntentClean uses synthetic data and the UCI restaurant tables for model
development. Fit on the training partitions, apply augmentation within
training, and use the validation partitions for model and threshold
selection and early stopping where supported. The Mendeley POS export is
reserved for final evaluation after the model and thresholds are frozen.
Keep real and synthetic metrics separate.

## Synthetic benchmark

Generate the seeded data with the command in the README. Its training,
validation, and test splits use disjoint outlet and source groups. The
synthetic test split covers labelled cases such as refunds and settlement
conflicts that the public POS export cannot support.

## Real restaurant development data

Medelln, R. & Serna, J. (2011). *Restaurant & Consumer Data*. UCI Machine
Learning Repository. DOI 10.24432/C5DP41. CC BY 4.0.
[Publisher record and field descriptions](https://archive.ics.uci.edu/dataset/232/restaurant+consumer+data)

The development subset uses only `geoplaces2.csv` (restaurant locations) and
`chefmozcuisine.csv` (restaurant cuisines). These support real examples of
schema mapping, text normalization and same-source outlet linking. The
published `price` column records price tiers, so it stays categorical.
Source links come from the publisher's `placeID` and are stored as labels in
separate JSON files. A shared name keeps rows in the same partition and
does not establish that two records are the same outlet. Synthetic data
supplies labelled order, refund, and settlement scenarios. The UCI export
also contains consumer tables, which are outside this development subset.

Download the two files to `data/raw/uci-restaurant-232/` or use the copies
already downloaded there. Run `python -m training.real_development --seed
20260407`. The command checks the locally pinned source hashes and writes
UTF-8 development files with row provenance under `data/development/`.
It groups by restaurant identity and keeps matching normalized names
together even when they have different place IDs. A seeded 80/20 group
split produces 101 training groups and 25 validation groups.
[Publisher ZIP](https://archive.ics.uci.edu/static/public/232/restaurant+consumer+data.zip)

The two files contain 130 location rows and 916 cuisine rows. Of the
cuisine rows, 804 refer to place IDs outside the location table and stay
outside the development splits. The remaining location and linked cuisine
rows split into 105 locations and 88 cuisine rows for training, and
25 locations and 24 cuisine rows for validation.

## Real POS holdout

Engel, M. M., Gaol, F. L., Kurniawan, A., & Budiharto, W. (2026).
*Anonymous Transactional Dataset*, version 2. Mendeley Data.
DOI 10.17632/kcgf45y24m.2. The repository lists CC BY 4.0. The accompanying
paper describes academic and non-commercial access. IntentClean uses it
for the course evaluation. [Publisher record](https://data.mendeley.com/datasets/kcgf45y24m/2)
· [Accompanying paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12907624/)

The files come from three outlets of a food and beverage business in
Surabaya, Indonesia. The publisher prepared the anonymized export from
January–September 2025 POS records. The product catalog is a reference
file. The source contains receipt totals and tax, and its published field
definitions distinguish those amounts. Refunds and marketplace payouts
are outside the available data. [Data dictionary](https://pmc.ncbi.nlm.nih.gov/articles/PMC12907624/#sec0015)

### Reproduce the review sample

1. Download version 2 from the publisher. Extract `Transactions.csv` and
   `Products.csv` into `data/raw/mendeley-kcgf45y24m-v2/` using their original
   filenames. The workspace already contains verified copies of these files.
   [Versioned archive](https://data.mendeley.com/public-api/zip/kcgf45y24m/download/2)
2. From the repo root run `python -m training.real_holdout --seed 20260406`.
   Use `--output` with a new directory for a rerun. The command checks both
   publisher SHA-256 digests and writes a summary and review template under
   `data/holdout/`. Both `data/raw/` and `data/holdout/` are ignored by Git.
3. Have two reviewers independently label copies of `review_template.csv`.
   Use `source_row` to find the original record and `row_id` to join labels.
   Record the field, issue code, expected action, expected value where
   supported, and the evidence. Use `no_change` for reviewed clean cases
   and `review` when evidence is insufficient. If a receipt needs several
   labels, repeat its ID on one row per label. Have a third reviewer reconcile
   disagreements before scoring any repairs.

The source-specific receipt number and date hints are used for ingestion.
Keep these supplied hints outside learned features and automated mapping
scores. The local sample contains 50 receipts allocated across the three
outlets (17, 17, and 16). It is a review set and is pending adjudicated
labels. The archived CSV has 53,820 receipts. The observed outlet counts
are SHOP001 26,250, SHOP002 10,817, and SHOP003 16,753. The paper reports
different totals for SHOP002 and SHOP003, so the preparation summary records
counts from the verified archive. [Paper, Table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12907624/#sec0015)

## Fodors–Zagat outlet matching

Primpeli, A. & Bizer, C. (2020). *Restaurants (Fodors-Zagats),
Augmented Version, Fixed Splits*, V1. ICPSR Linkage Library.
DOI 10.3886/E127242V1. The supplied files are in `GS Dataset/`.
The repository record provides public download information. A specific
redistribution licence was not verified for this bundle, so the raw
archive, extracted listings, and split files remain local and Git-ignored.
[Publisher record](https://linkagelibrary.icpsr.umich.edu/linkagelibrary/project/127242/version/V1/view)

The archive has 533 Fodors and 331 Zagat listings. The three local pair
files contain 112 positives and 554 negatives in total. The publisher
description reports 488 negatives, so the experiment records the counts
from the actual supplied files. The original lists share individual
records across partitions. IntentClean pooled their labels and froze a
new outlet-disjoint assignment before fitting. These are US restaurant
listings. They provide no evidence of performance on Indian data or orders.
[Split protocol and W6 results](w6_fodors_zagat.md)

## Restaurant sales missing-value experiment

Ahmed Mohamed, *Restaurant Sales–Dirty Data for Cleaning Training*, Kaggle.
The supplied metadata describes it as synthetic and lists CC BY-SA 4.0.
The Kaggle licence field could not be independently confirmed. The
local input is `restaurant_sales_data.csv` in the repository root.
Its SHA-256 is
`6cd96d096a68d0485b67eca4803f2b089c4adde69e15fcae0ceed39f527518fd`.
The raw CSV, split manifest with Order IDs, and model artifact are
kept out of Git. [Kaggle dataset](https://www.kaggle.com/datasets/ahmedmohamed2003/restaurant-sales-dirty-data-for-cleaning-training)

The experiment evaluates Price and Quantity estimates on masked synthetic
orders. The available Item features were insufficient on validation.
The experiments do not measure real-world missing-value accuracy.
[Protocol and results](w3_restaurant_missing.md)
