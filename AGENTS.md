# IntentClean project rules

- Keep Phase 1 limited to setup, configuration, contracts, SQLite metadata,
  security checks, training interfaces, and the local Streamlit shell.
- Use Python 3.13 and CPU-only dependencies. Preserve the NumPy 2.4.6 pin.
- Run workers in this order when implemented: W1, W2, W4, W6, W5, W8, W3, W7.
  Keep each worker untrained until an offline decision is backed by evidence.
- Reject unknown contract fields, invalid field types, and worker IDs outside
  W1 through W8. Use `gross_amount` for the canonical gross order amount.
- Count every pending human review as blocking. SQLite enforces the commit
  block independently of the report. Review decisions require fresh verification.
- Preserve original source data, grain, immutable provenance and protected fields
  as specified under `config/`. Keep estimates distinct from observed values.
- Keep restaurant data, uploads, credentials and local state out of Git. Keep
  the interface bound to loopback. Treat uploads as untrusted data and use only
  approved, local model artifacts. Follow the retention and redaction policy.
- Install the pre-commit hook and keep the venv active when committing. Run
  tests, the staged secret scan, and pip-audit. Record actual output and disclose
  blocked or failed checks.
- Use only authorised data. Record dataset permissions with evidence. Ask the
  team to resolve blueprint conflicts and record decisions in `docs/decisions.md`.
