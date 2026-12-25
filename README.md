# IntentClean

IntentClean is a CPU-only restaurant data cleaner. Phase 1 provides the data
and job contracts, a local metadata store, and an empty Streamlit shell.

## Setup

Install Git and [CPython 3.13](https://www.python.org/downloads/). Open a terminal
in the repository root after cloning. On macOS, use macOS 14 or later for the
pinned Apple Silicon NumPy and SciPy wheels. The Python distribution supplies
SQLite. The schema uses strict tables and JSON validation.

### macOS

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pre_commit install
```

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pre_commit install
```

If PowerShell blocks script activation, use Command Prompt with
`.venv\Scripts\activate.bat`, then run the same install commands. Keep the
environment active for commits so the hook can find `detect-secrets-hook`.

### Checks and app

```sh
python -m pip check
python -m pytest
python -m pre_commit run --all-files
python -m pip_audit
python -m streamlit run app.py
```

Open <http://127.0.0.1:8501>. Stop the server with Ctrl+C. Keep the app bound
to loopback. For the checks recorded during Phase 1, see
[security checks](docs/security_checks.md). See [data sources](docs/data_sources.md)
and [retention and redaction](docs/data_retention.md) before using any dataset.

For local development, create ignored directories as needed. On macOS, run
`mkdir -p data/raw data/staging data/master`. In PowerShell, run
`New-Item -ItemType Directory -Force -Path data/raw,data/staging,data/master`.
The app shell does not create or ingest job files.

The Section 12 module placeholders reserve paths for future phases.
`training.benchmark.benchmark` accepts an extractor, candidate, labelled
training and evaluation splits, and a scoring function. It measures fit and
prediction wall time and returns metrics computed by the scorer.
