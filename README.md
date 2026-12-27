# IntentClean

IntentClean is a local, CPU-only restaurant data cleaner. This repository
includes the Phase 6 interface and phases 1–5 of the [blueprint](docs/BLUEPRINT.md). It contains
source ingestion, a local CPU detector, eight read-only workers, and
orchestration, independent verification, a local review workflow, and
verified master publication.

## Setup and run

Use Python 3.13. From the repository root on macOS or Linux:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m training.generate --output data/synthetic --seed 20260403 --split-seed 20260404 --corruption-seed 20260405
python -m pytest -q
```

On Windows PowerShell, create and activate the environment with
`py -3.13 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then run the
same install, generation, and test commands. Package installation may need
access to a package index or local wheels. Ingestion, generation, and the
tests run offline. The generator requires a new output directory on each run.
SQLite is supplied by Python and is unused in Phase 1.

## Phase 6 local workspace

After installing the requirements, run this from the project root. The demo needs no generated data.

```sh
python -m streamlit run app.py --server.port 8511
```

Open [the workspace](http://127.0.0.1:8511). Select **Run sample** for a rules-only
demonstration using the bundled six orders. Inspect the PARTIAL verdict and
the five integrity checks. For this demonstration assume day/month/year dates
and that Total_Sales means gross sales. Under **Review**, select DMY for
each ambiguous date and approve the gross_amount mapping. Select **Apply
decisions and verify**. Reopen the earlier PARTIAL report in **Run history**
to compare it with the VERIFIED revision. **Downloads** includes a ZIP of
the report, audit CSV, unresolved issues, eligible CSV tables and verified
Parquet files when available.

For real uploads select **Upload**, add one or more uniquely named CSV or XLSX
files, then choose **Clean files**. This uses the frozen worker registry and
requires its trusted artifacts under `models/slm/`. The job fails if they
are absent or inconsistent. These local joblib files are excluded from Git.
No trusted source declarations are inferred from filenames. The UI uses the
default Phase 5 pipeline. See [final evaluation](docs/final_repair_evaluation.md)
for the separate synthetic run with explicit source declarations.

The app binds to loopback for a single trusted operator. Copies of uploads,
including failed submissions, and run history persist under `data/workspace/`.
Keep this directory private. Only remove it after closing the app and saving
any needed results. Downloads can contain local paths and original values.
Quality scores describe observable checks. They cannot establish accuracy on
unlabelled restaurant records.

## Ingest a source

```python
from pathlib import Path

from src.ingest import ingest

result = ingest(Path("tests/fixtures/pos_mg_road.csv"), source_id="pos-mg-road")
for sheet in result.sheets:
    print(sheet.table, sheet.grain_problem, sheet.candidates)
    print(sheet.n_input, sheet.n_parsed, sheet.n_quarantined)
    for warning in sheet.date_warnings:
        print(warning.code, warning.raw_value)
```

Ingestion accepts UTF-8 CSV with an optional BOM and XLSX up to 25 MB per
file. XLSX files also have a 250 MB expanded size limit. The intake assigns a
SHA-256 digest and immutable source and row coordinates. Supply a stable
`source_id` when two sources can deliver identically named files with the
same contents. For CSV, `source_row` is the physical line where the logical
record starts. Each XLSX worksheet is considered independently.

Parsed rows retain the original headers and cell strings. Canonical ISO
dates and plain decimal values can also have separate lexical shadows.
XLSX formula expressions are retained when the workbook supplies them and
formula cells are recorded without evaluation. Intake preserves text IDs
and simple XLSX zero-padding masks. The sample fixture represents the
blueprint's dashes in `Ext_Ref` as empty cells.

Unknown or ambiguous grain, malformed records, and missing identifying
values are quarantined with reasons. A caller can supply `declared_table`
from confirmed source metadata to resolve a table collision. A settlement
without an explicit line-ID header needs a confirmed
`settlement_grain="payout"` or `settlement_grain="line"`. Ambiguous dates
such as `03/04/2026` stay in their original form with a warning.
The accounting excludes the header and includes blank records and recoverable
malformed records. A malformed quoted CSV record that extends to end of
file is one quarantined record because there is no reliable boundary within it.

## Synthetic benchmark

- `data/synthetic/clean/<split>/<source>/<table>.csv` contains 10,000 base
  orders, 1,000 overlapping order observations, items, payouts, 1,000
  listings, and a 20-outlet registry across three order channels.
- `data/synthetic/scenarios/<rate>pct/<split>/data/` contains each corrupted
  CSV export. Each scenario has its own seed and starts from that split's
  clean files.
- Each scenario's `manifest.json` records cells, header aliases, and inserted
  replay rows. Its `gold.json` holds schema mappings, duplicate and outlet
  pairs, conflicts, and legitimate anomalies. Labels live outside the CSVs.
- `data/synthetic/summary.json` records splits, seeds, exact row counts, and
  corruption denominators and event totals.

The split assigns 6/2/2 of the ten outlet and source groups. Related
orders, items, payouts, listings, and labeled pair members stay together.
Source IDs are group-specific. Channel names and listing platforms can recur
across splits. The 5%, 10%, and 20% targets apply to each operation's eligible
sites, rounded to the nearest whole event with a minimum of one for rare
families. A header alias counts as one header event and a replay as one row
event. The replay manifest lists every inserted cell with a null gold cell
value because the replay row is absent from the clean export. For a header
event, `field` is the clean column name and the header row ID identifies its
source file.

All money is synthetic INR. Gross is the sum of item lines before discounts and
tax. Net is gross less discount, plus tax, less refund, with zero net for a
cancellation. Marketplace payout is net less commission and fee in this
synthetic dataset. Real exports require confirmed source definitions.

## Version control

Input files, generated datasets and local environments are ignored by Git.
The six-row synthetic CSV fixture is allowed in Git as a test asset.

## Real data

Use the restaurant-grouped UCI splits alongside the synthetic training and
validation splits. Reserve the versioned Mendeley POS export for final
offline evaluation. These commands check the local source files, prepare
the development splits, and prepare a 50-receipt manual-review sample.

```sh
python -m training.real_development --seed 20260407
python -m training.real_holdout --seed 20260406
```

Use `--output` with a new directory to repeat either preparation.
See [data sources and evaluation](docs/data_sources.md) for the download,
attribution, observed row counts, and review protocol.

## Train, validate, and run the Phase 2 detector

With the Python 3.13 environment active and the synthetic and UCI development
files prepared, run:

```sh
python -m training.detector --seed 20260408 --model models/detector.json
python -m training.benchmark --model models/detector.json --output experiments/phase2-validation.json
python -m src.detect tests/fixtures/pos_mg_road.csv --model models/detector.json --output data/phase2/sample-issues.json
python -m pytest -q
```

Pass one or more local CSV/XLSX files to `src.detect`. It defaults to hybrid
mode. Use `--mode rules` for detection without a model or `--mode ml` for the
learned-only comparison. Use `--settlement-grain payout` or `line` when you
have confirmed the settlement grain. The output is an array of `Issue`
objects batched by source, issue code and column. Each batch retains the
per-site evidence and model scores. The source files remain read-only.

See the [Phase 2 validation notes](docs/phase2_validation.md) for the scoring
units, supported UCI validation cases, and rule-only coverage. Machine-readable
per-code and per-family results are in
[`experiments/phase2-validation.json`](experiments/phase2-validation.json).

## Train and compare the Phase 3 candidates

```sh
python -m training.freeze --seed 20260409
python -m pytest -q
```

The command name is retained for compatibility. It trains and compares
candidates and saves experimental artifacts and metrics. The
[runtime registry](config/model_registry.yaml) is published separately
by the Phase 3 qualification and release commands. The generated
Joblib files are ignored by Git. To run a separate experiment, add
`--output <new-directory>`. See the [worker validation report](docs/phase3_validation.md)
for the preliminary metrics and limitations.

## Expanded 400,000-row training plan

See the [training scale and capacity report](docs/training_400k.md) for the
prepared synthetic and Chicago datasets, the source-row versus fitting-row
counts, and the CPU timing pilot. The qualification benchmark used the configured minimum of 400,000
fitting feature rows.

The [expanded POS benchmark](docs/phase3_pos_benchmark.md) combines a
separate bakery transaction export with the larger synthetic development
set. See that report for the pinned source, fitting-row count, and
measured CPU runtimes.

## Stage a candidate with Phase 4

```sh
python -m src.orchestrate tests/fixtures/pos_mg_road.csv --output data/phase4/pos-demo
```

The runner dispatches and orders rules-worker proposals, stages a
candidate, and writes a reconciled audit ledger. See the
[Phase 4 notes](docs/phase4_orchestration.md) for scheduling, the optional
router experiment, and the output contracts.

## Run Phase 5 verification

```sh
python -m src.loop tests/fixtures/pos_mg_road.csv --output data/phase5/fixture
```

Pass any local CSV or XLSX and a new output directory. Use
`--rules-only` for an explicitly rules-only run without local model
binaries. The CLI writes the report, audit CSV, unresolved issues, and
verdict-labelled tables. When the quality threshold, all five hard gates,
and the blocking-issue check pass, it publishes the Parquet and SQLite
master. See the [Phase 5 verification notes](docs/phase5_verification.md)
for the worker release, CLI review and reproduction commands.
